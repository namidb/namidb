//! `CALL db.propertyKeys()` keeps every property key once data is flushed.
//!
//! Through 3.6.0 the procedure answered from the declared schema, legacy
//! typed-column stats and the memtable, so a property without a
//! `PropertyDef` (it rides in the overflow stream / property pages at flush)
//! vanished from the answer as soon as its rows were flushed. 3.6.1 records
//! each node SST's key set in the manifest; SSTs without the set fall back to
//! their per-label stats and, when those cannot cover the SST, to the
//! property page catalog, read once per process.
//!
//! Every call is counted against a recording object store: a call on a
//! manifest that carries the key sets makes no request at all.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value;
use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::{NamespacePaths, NodeWriteRecord, SstKind, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// Counts every request while recording is on.
#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn ObjectStore>,
    recording: AtomicBool,
    log: Mutex<Vec<(&'static str, String)>>,
}

impl CountingStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            recording: AtomicBool::new(false),
            log: Mutex::new(Vec::new()),
        })
    }

    fn start(&self) {
        self.log.lock().unwrap().clear();
        self.recording.store(true, Ordering::SeqCst);
    }

    fn stop(&self) -> Vec<(&'static str, String)> {
        self.recording.store(false, Ordering::SeqCst);
        std::mem::take(&mut *self.log.lock().unwrap())
    }

    fn note(&self, op: &'static str, path: &Path) {
        if self.recording.load(Ordering::SeqCst) {
            self.log.lock().unwrap().push((op, path.to_string()));
        }
    }
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore")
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
        self.note("PUT", location);
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.note("PUT_MULTIPART", location);
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.note(if options.head { "HEAD" } else { "GET" }, location);
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if let Some(prefix) = prefix {
            self.note("LIST", prefix);
        }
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
        self.note("COPY", to);
        self.inner.copy_opts(from, to, options).await
    }
}

/// `Item` declares a unique `uid` and an indexed `grp`; everything else the
/// nodes carry is undeclared.
fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Item".into(),
            properties: vec![
                PropertyDef::new("uid", DataType::Utf8, false)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("grp", DataType::Int64, true)
                    .unwrap()
                    .with_indexed(true),
            ],
        })
        .unwrap()
        .build()
}

fn item(i: usize, extra: &[(&str, Value)]) -> NodeWriteRecord {
    let mut properties = BTreeMap::from([
        ("uid".to_string(), Value::Str(format!("item-{i}"))),
        ("grp".to_string(), Value::I64((i % 7) as i64)),
        ("d".to_string(), Value::Date(19_000 + i as i32)),
        (
            "dt".to_string(),
            Value::DateTime(1_700_000_000_000_000 + i as i64),
        ),
        ("emb".to_string(), Value::Vec(vec![0.25, 0.5, i as f32])),
        ("txt".to_string(), Value::Str(format!("text {i}"))),
    ]);
    for (name, value) in extra {
        properties.insert((*name).to_string(), value.clone());
    }
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn record(properties: &[(&str, Value)]) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: properties
            .iter()
            .map(|(name, value)| ((*name).to_string(), value.clone()))
            .collect(),
        schema_version: 1,
        ..Default::default()
    }
}

async fn property_keys(writer: &WriterSession) -> BTreeSet<String> {
    let snapshot = writer.snapshot();
    let query = parse("CALL db.propertyKeys() YIELD propertyKey").unwrap();
    let plan = optimize(lower(&query).unwrap(), &StatsCatalog::empty());
    execute(&plan, &snapshot, &Params::new())
        .await
        .unwrap()
        .iter()
        .map(|row| match row.get("propertyKey") {
            Some(RuntimeValue::String(key)) => key.clone(),
            other => panic!("propertyKey must be a string, got {other:?}"),
        })
        .collect()
}

fn assert_has(keys: &BTreeSet<String>, expected: &[&str], when: &str) {
    for key in expected {
        assert!(keys.contains(*key), "{when}: `{key}` missing from {keys:?}");
    }
}

fn node_ssts(writer: &WriterSession) -> Vec<namidb_storage::SstDescriptor> {
    writer
        .snapshot()
        .manifest()
        .manifest
        .ssts
        .iter()
        .filter(|sst| sst.kind == SstKind::Nodes)
        .cloned()
        .collect()
}

const ITEM_KEYS: &[&str] = &["uid", "grp", "d", "dt", "emb", "txt"];

#[tokio::test]
async fn property_keys_survive_flush_compaction_and_restart() {
    let store = CountingStore::new();
    let paths = NamespacePaths::new("tenants", NamespaceId::new("pk-flush").unwrap());
    let mut writer = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();

    for i in 0..100 {
        writer
            .upsert_node("Item", NodeId::new(), &item(i, &[]))
            .unwrap();
    }
    for i in 0..10 {
        writer
            .upsert_node(
                "Other",
                NodeId::new(),
                &record(&[("name", Value::Str(format!("o{i}")))]),
            )
            .unwrap();
    }
    // An unlabelled node and a null-valued key (a null is no key).
    writer
        .upsert_node_with_labels(
            std::iter::empty::<String>(),
            NodeId::new(),
            &record(&[("solo", Value::Bool(true)), ("gone", Value::Null)]),
        )
        .unwrap();
    writer.commit_batch().await.unwrap();

    let before = property_keys(&writer).await;
    assert_has(&before, ITEM_KEYS, "before flush");
    assert_has(&before, &["name", "solo"], "before flush");
    assert!(
        !before.contains("gone"),
        "a null value is no key: {before:?}"
    );

    writer.flush(schema()).await.unwrap();
    let ssts = node_ssts(&writer);
    assert!(!ssts.is_empty());
    for sst in &ssts {
        let keys = sst
            .property_keys
            .as_ref()
            .expect("a flushed node SST records its key set");
        assert!(!keys.truncated);
        assert_has(
            &keys.keys.iter().cloned().collect(),
            &["emb", "solo", "name"],
            "flushed key set",
        );
    }
    store.start();
    let after_flush = property_keys(&writer).await;
    let requests = store.stop();
    assert_eq!(after_flush, before, "flush must not change the answer");
    assert!(
        requests.is_empty(),
        "answered from the manifest, no request: {requests:?}"
    );

    // A second generation adds a key only it carries (a list), then
    // compaction merges both generations.
    for i in 100..150 {
        writer
            .upsert_node(
                "Item",
                NodeId::new(),
                &item(
                    i,
                    &[(
                        "late",
                        Value::List(vec![Value::Str("x".into()), Value::I64(1)]),
                    )],
                ),
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    assert_has(&property_keys(&writer).await, &["late"], "second flush");

    let outcome = writer.compact_l0(&schema()).await.unwrap();
    assert!(outcome.new_ssts_written > 0, "compaction ran: {outcome:?}");
    for sst in node_ssts(&writer) {
        assert!(
            sst.property_keys.as_ref().is_some_and(|k| !k.truncated),
            "compaction output records its key set: {:?}",
            sst.path
        );
    }
    let after_compaction = property_keys(&writer).await;
    assert_has(&after_compaction, ITEM_KEYS, "after compaction");
    assert_has(
        &after_compaction,
        &["late", "name", "solo"],
        "after compaction",
    );
    drop(writer);

    // Restart: a fresh session on the same store.
    let reopened = WriterSession::open(store.clone(), paths).await.unwrap();
    store.start();
    let after_restart = property_keys(&reopened).await;
    let requests = store.stop();
    assert_eq!(after_restart, after_compaction);
    assert!(requests.is_empty(), "restart, first call: {requests:?}");
}

/// Strip `property_keys` from every SST of the current manifest body, as a
/// manifest written by 3.6.0 (or rewritten by it after a rollback) has it.
async fn strip_key_sets(
    store: &CountingStore,
    paths: &NamespacePaths,
    writer: &WriterSession,
) -> usize {
    let version = writer.snapshot().manifest().manifest.version;
    let path = paths.manifest_version(version);
    let body = store.inner.get(&path).await.unwrap().bytes().await.unwrap();
    let mut json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let mut stripped = 0;
    for sst in json["ssts"].as_array_mut().unwrap() {
        if sst
            .as_object_mut()
            .unwrap()
            .remove("property_keys")
            .is_some()
        {
            stripped += 1;
        }
    }
    store
        .inner
        .put(&path, serde_json::to_vec(&json).unwrap().into())
        .await
        .unwrap();
    stripped
}

#[tokio::test]
async fn sst_without_a_key_set_falls_back_to_its_catalog_once() {
    let store = CountingStore::new();
    let paths = NamespacePaths::new("tenants", NamespaceId::new("pk-legacy").unwrap());
    let mut writer = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();
    for i in 0..60 {
        writer
            .upsert_node("Item", NodeId::new(), &item(i, &[]))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    // Scalar-only keys in a second SST: its per-label stats cover it.
    for i in 0..20 {
        writer
            .upsert_node(
                "Other",
                NodeId::new(),
                &record(&[("name", Value::Str(format!("o{i}")))]),
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    assert_eq!(strip_key_sets(&store, &paths, &writer).await, 2);
    drop(writer);

    let reopened = WriterSession::open(store.clone(), paths).await.unwrap();
    assert!(node_ssts(&reopened)
        .iter()
        .all(|sst| sst.property_keys.is_none()));

    store.start();
    let first = property_keys(&reopened).await;
    let requests = store.stop();
    assert_has(&first, ITEM_KEYS, "SST without a key set");
    assert_has(&first, &["name"], "SST without a key set");
    // `emb` (a vector) is in no stat of that SST: it can only have come
    // from its property page catalog. Only that SST opens its catalog, at
    // most a HEAD and three ranged GETs (none here when the objects this
    // process just wrote are still in its fresh-object cache).
    assert!(
        requests.iter().all(|(_, path)| path.ends_with(".npp")),
        "only property page reads: {requests:?}"
    );
    assert!(
        requests.len() <= 4,
        "one bounded catalog read: {requests:?}"
    );

    store.start();
    let second = property_keys(&reopened).await;
    let requests = store.stop();
    assert_eq!(second, first);
    assert!(
        requests.is_empty(),
        "the catalog names are remembered: {requests:?}"
    );
}

#[tokio::test]
async fn an_sst_over_the_key_cap_still_lists_every_key() {
    let store = CountingStore::new();
    let paths = NamespacePaths::new("tenants", NamespaceId::new("pk-cap").unwrap());
    let mut writer = WriterSession::open(store.clone(), paths).await.unwrap();
    let wide: Vec<(String, Value)> = (0..600)
        .map(|i| (format!("k{i:03}"), Value::List(vec![Value::I64(i)])))
        .collect();
    let wide_ref: Vec<(&str, Value)> = wide
        .iter()
        .map(|(name, value)| (name.as_str(), value.clone()))
        .collect();
    writer
        .upsert_node("Item", NodeId::new(), &record(&wide_ref))
        .unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    let ssts = node_ssts(&writer);
    assert!(ssts.iter().all(|sst| sst
        .property_keys
        .as_ref()
        .is_some_and(|k| k.truncated && k.keys.is_empty())));

    let keys = property_keys(&writer).await;
    for (name, _) in &wide {
        assert!(keys.contains(name), "`{name}` missing");
    }
}

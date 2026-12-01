//! 3.6 gate round 4 (r4-uniq): the first unique-key batch after the writer's
//! own flush reads no object-store bytes.
//!
//! Batches of new unique keys into a growing label, with a flush between
//! batches, used to pay a HEAD and a chain of dependent ranged GETs on the
//! equality sidecar the flush had just uploaded (and, after a compaction,
//! on the merged one), because the 3.6 unique check seeds its keys from the
//! committed sidecars. The uploader now keeps the verified HEAD and the
//! single-PUT body of each object it creates (`crate::fresh_objects`), so
//! the probe is served in-process. These tests count the requests on the
//! probe path with the mechanism on and off, and check that the answers
//! (hits, misses, a duplicate) are identical in both modes, on the writer,
//! on a concurrent-write fork and after a restart.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::value::Value;
use namidb_storage::{NamespacePaths, NodeWriteRecord, UniqueProbe, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Reads {
    gets: usize,
    heads: usize,
}

#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn ObjectStore>,
    reads: Arc<Mutex<Reads>>,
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
        // Only SST objects and their sidecars: the probe path under test.
        if location.as_ref().contains("/sst/") {
            let mut reads = self.reads.lock().unwrap();
            if options.head {
                reads.heads += 1;
            } else {
                reads.gets += 1;
            }
        }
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

impl CountingStore {
    fn take(&self) -> Reads {
        std::mem::take(&mut *self.reads.lock().unwrap())
    }
}

fn schema() -> namidb_core::Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Ident".into(),
            properties: vec![PropertyDef::new("key", DataType::Utf8, false)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .label(LabelDef {
            name: "Acct".into(),
            properties: vec![PropertyDef::new("code", DataType::Int64, false)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .build()
}

fn record(property: &str, value: Value) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([(property.to_string(), value)]),
        schema_version: 1,
        ..Default::default()
    }
}

/// What one mode observed: the requests of the first probe batch after
/// each flush, and every probe answer (as a comparable string).
#[derive(Debug, Default)]
struct Run {
    reads_after_flush: Vec<Reads>,
    answers: Vec<String>,
}

fn answer(probe: UniqueProbe, ids: &BTreeMap<String, NodeId>) -> String {
    match probe {
        UniqueProbe::Conflict(id) => {
            let owner = ids
                .iter()
                .find(|(_, held)| **held == id)
                .map(|(key, _)| key.clone())
                .unwrap_or_else(|| "?".into());
            format!("conflict:{owner}")
        }
        UniqueProbe::NoConflict => "free".into(),
        UniqueProbe::Unindexable => "unindexable".into(),
    }
}

/// Grow `Ident` (String key) and `Acct` (Int64 key) by `per_batch` rows per
/// round, flushing after each round. Before staging a round, probe its keys
/// the way a batched `UNWIND ... CREATE` does (`prime_unique_string_keys`
/// for the String key, `prime_unique_keys` for the integer one) plus a
/// per-row probe of every key and of one key that already exists, and
/// count the SST reads of that probe pass.
async fn run(name: &str, budget: Option<usize>, rounds: usize, per_batch: usize) -> Run {
    namidb_storage::fresh_objects::set_budget_for_tests(budget);
    let counting = Arc::new(CountingStore {
        inner: Arc::new(InMemory::new()),
        reads: Arc::default(),
    });
    let store: Arc<dyn ObjectStore> = counting.clone();
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    let mut ids: BTreeMap<String, NodeId> = BTreeMap::new();
    let mut out = Run::default();
    for round in 0..rounds {
        let keys: Vec<String> = (0..per_batch)
            .map(|i| format!("k{round:02}-{i:05}"))
            .collect();
        let codes: Vec<Vec<Value>> = (0..per_batch)
            .map(|i| vec![Value::I64((round * per_batch + i) as i64)])
            .collect();
        counting.take();
        writer
            .prime_unique_string_keys("Ident", "key", &keys)
            .await
            .unwrap();
        writer
            .prime_unique_keys("Acct", &["code".to_string()], &codes)
            .await
            .unwrap();
        for key in &keys {
            let probe = writer
                .unique_probe("Ident", &[("key", &Value::Str(key.clone()))], None)
                .await
                .unwrap();
            out.answers.push(answer(probe, &ids));
        }
        for code in &codes {
            let probe = writer
                .unique_probe("Acct", &[("code", &code[0])], None)
                .await
                .unwrap();
            out.answers.push(answer(probe, &ids));
        }
        if round > 0 {
            // A key of the previous round: the duplicate must still be seen.
            let old = format!("k{:02}-00007", round - 1);
            let probe = writer
                .unique_probe("Ident", &[("key", &Value::Str(old.clone()))], None)
                .await
                .unwrap();
            out.answers.push(answer(probe, &ids));
            let probe = writer
                .unique_probe(
                    "Acct",
                    &[("code", &Value::I64(((round - 1) * per_batch + 7) as i64))],
                    None,
                )
                .await
                .unwrap();
            out.answers.push(answer(probe, &ids));
        }
        out.reads_after_flush.push(counting.take());
        for (key, code) in keys.iter().zip(&codes) {
            let id = NodeId::new();
            writer
                .upsert_node("Ident", id, &record("key", Value::Str(key.clone())))
                .unwrap();
            ids.insert(key.clone(), id);
            let acct = NodeId::new();
            writer
                .upsert_node("Acct", acct, &record("code", code[0].clone()))
                .unwrap();
            ids.insert(
                format!(
                    "code:{}",
                    match &code[0] {
                        Value::I64(v) => *v,
                        _ => unreachable!(),
                    }
                ),
                acct,
            );
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
    }

    // A concurrent-write fork has its own, empty unique index: it seeds
    // from the sidecars too, and must see the same holders.
    let fork = writer.fork_for_concurrent_write().unwrap();
    for key in ["k00-00003", "k01-00004", "new-on-fork"] {
        let probe = fork
            .unique_probe("Ident", &[("key", &Value::Str(key.into()))], None)
            .await
            .unwrap();
        out.answers.push(format!("fork:{}", answer(probe, &ids)));
    }
    drop(fork);

    // Restart: a fresh session over the same store answers the same.
    drop(writer);
    let writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    for key in ["k00-00001", "k02-00009", "never-written"] {
        let probe = writer
            .unique_probe("Ident", &[("key", &Value::Str(key.into()))], None)
            .await
            .unwrap();
        out.answers.push(format!("restart:{}", answer(probe, &ids)));
    }
    for code in [3i64, 2 * per_batch as i64 + 5, -1] {
        let probe = writer
            .unique_probe("Acct", &[("code", &Value::I64(code))], None)
            .await
            .unwrap();
        out.answers.push(format!("restart:{}", answer(probe, &ids)));
    }
    namidb_storage::fresh_objects::set_budget_for_tests(None);
    out
}

#[tokio::test]
async fn a_unique_batch_after_the_writers_own_flush_reads_no_sst_bytes() {
    if !namidb_storage::unique_point_seed_enabled()
        || !namidb_storage::unique_point_seed_any_type_enabled()
    {
        return;
    }
    let rounds = 4;
    let per_batch = 300;
    // Off first: the old behaviour (every probe after a flush reads the new
    // sidecars from the store).
    let old = run("r4-fresh-off", Some(0), rounds, per_batch).await;
    let new = run("r4-fresh-on", Some(64 * 1024 * 1024), rounds, per_batch).await;
    eprintln!("off: {:?}", old.reads_after_flush);
    eprintln!("on:  {:?}", new.reads_after_flush);

    // Same answers in both modes, and the right ones.
    assert_eq!(old.answers, new.answers);
    let conflicts = new
        .answers
        .iter()
        .filter(|a| a.starts_with("conflict:"))
        .count();
    assert_eq!(
        conflicts,
        2 * (rounds - 1),
        "one String and one integer duplicate per round"
    );
    assert!(new.answers.iter().filter(|a| *a == "free").count() == 2 * rounds * per_batch);
    assert!(new.answers.contains(&"fork:conflict:k00-00003".to_string()));
    assert!(new.answers.contains(&"fork:conflict:k01-00004".to_string()));
    assert!(new.answers.contains(&"fork:free".to_string()));
    assert!(new
        .answers
        .contains(&"restart:conflict:k00-00001".to_string()));
    assert!(new
        .answers
        .contains(&"restart:conflict:k02-00009".to_string()));
    assert!(new.answers.contains(&"restart:conflict:code:3".to_string()));
    assert!(new.answers.contains(&"restart:free".to_string()));

    // Round 0 has no SST yet. Every later round probes the sidecars the
    // previous flush wrote: the old path reads them from the store, the
    // new one reads nothing.
    for (round, reads) in old.reads_after_flush.iter().enumerate().skip(1) {
        assert!(
            reads.gets > 0,
            "round {round}: the old path must read the new sidecar ({reads:?})"
        );
    }
    for (round, reads) in new.reads_after_flush.iter().enumerate() {
        assert_eq!(
            *reads,
            Reads::default(),
            "round {round}: a batch after the writer's own flush must read no SST bytes"
        );
    }
    assert!(namidb_storage::fresh_objects::served_reads() > 0);
}

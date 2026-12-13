//! Durable, resumable vector base builds (3.6 c-t2b): a V5 base build from
//! the node corpus that stops after a checkpoint (the process died, the
//! writer was replaced) continues from that checkpoint against the basis it
//! started from and installs the byte-identical base an uninterrupted build
//! produces. A job no build can resume any more (another engine installed
//! the index) is deleted by the open sweep, and a store without builds pays
//! two LISTs for that sweep.
#![cfg(feature = "vector-index")]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::stream::BoxStream;
use futures::TryStreamExt;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
use namidb_storage::search_build::{self, BuildCheckpointConfig, BuildKind};
use namidb_storage::search_lsm::{SearchLsmKind, SearchLsmStatus};
use namidb_storage::{Error, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use uuid::Uuid;

const DIM: usize = 8;
const DOCS: u64 = 600;

/// Every request the store saw, by kind and path.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Op {
    Get(String),
    List(String),
    Put(String),
}

#[derive(Debug)]
struct CountingStore {
    inner: InMemory,
    log: Mutex<Vec<Op>>,
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore")
    }
}

impl CountingStore {
    fn record(&self, op: Op) {
        self.log.lock().unwrap().push(op);
    }

    fn take_log(&self) -> Vec<Op> {
        std::mem::take(&mut *self.log.lock().unwrap())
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
        self.record(Op::Put(location.as_ref().to_string()));
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.record(Op::Put(location.as_ref().to_string()));
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.record(Op::Get(location.as_ref().to_string()));
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.record(Op::List(
            prefix.map(|p| p.as_ref().to_string()).unwrap_or_default(),
        ));
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.record(Op::List(
            prefix.map(|p| p.as_ref().to_string()).unwrap_or_default(),
        ));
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
                PropertyDef::new("embedding", DataType::FloatVector { dim: DIM as u32 }, true)
                    .unwrap(),
                PropertyDef::new("city", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

fn embedding(ordinal: u64) -> Vec<f32> {
    (0..DIM as u64)
        .map(|axis| {
            let mixed = ordinal
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left((axis * 7) as u32)
                ^ axis.wrapping_mul(0xD1B5_4A32_D192_ED03);
            ((mixed % 2001) as f32 / 1000.0) - 1.0
                + if axis == ordinal % DIM as u64 {
                    2.0
                } else {
                    0.0
                }
        })
        .collect()
}

fn doc(ordinal: u64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("embedding".into(), CoreValue::Vec(embedding(ordinal)));
    // The first documents have no filter value: the property is only Null
    // in the collector's spool until a value shows up.
    if ordinal >= 150 {
        properties.insert(
            "city".into(),
            CoreValue::Str(["madrid", "lima", "quito"][(ordinal % 3) as usize].into()),
        );
    }
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn id(ordinal: u64) -> NodeId {
    NodeId::from_uuid(Uuid::from_u128(
        0x0190_0000_0000_7000_8000_0000_0000_0000 + u128::from(ordinal),
    ))
}

fn descriptor() -> VectorIndexDescriptor {
    VectorIndexDescriptor {
        name: "doc_emb".into(),
        label: "Doc".into(),
        property: "embedding".into(),
        dim: DIM as u32,
        metric: VectorMetric::Cosine,
        r: 16,
        l_build: 32,
        alpha: 1.2,
        quantization: VectorQuantization::None,
    }
}

fn checkpoints(every_ids: u64, stop_after: Option<u32>) -> BuildCheckpointConfig {
    BuildCheckpointConfig {
        interval: Duration::from_secs(3600),
        bytes: u64::MAX,
        ttl: Duration::from_secs(3600),
        max_resumes: 3,
        remote_runs: true,
        min_member_bytes: 0,
        every_ids: Some(every_ids),
        stop_after,
    }
}

struct Namespace {
    counting: Arc<CountingStore>,
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
    name: String,
}

impl Namespace {
    fn new(name: &str) -> Self {
        let counting = Arc::new(CountingStore {
            inner: InMemory::new(),
            log: Mutex::new(Vec::new()),
        });
        Self {
            store: counting.clone(),
            counting,
            paths: NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
            name: name.into(),
        }
    }

    async fn open(&self) -> WriterSession {
        WriterSession::open(self.store.clone(), self.paths.clone())
            .await
            .unwrap()
    }

    fn checkpoint(&self, config: Option<BuildCheckpointConfig>) {
        search_build::set_config_override(&self.name, config);
    }

    async fn jobs(&self) -> Vec<String> {
        search_build::list_jobs(self.store.as_ref(), &self.paths)
            .await
            .unwrap()
    }

    async fn build_leases(&self) -> Vec<Path> {
        self.store
            .list(Some(&self.paths.pins_dir()))
            .map_ok(|meta| meta.location)
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .into_iter()
            .filter(|path| {
                path.filename()
                    .is_some_and(|name| name.starts_with(namidb_storage::paths::BUILD_PIN_PREFIX))
            })
            .collect()
    }

    async fn wait_no_jobs(&self) {
        for _ in 0..200 {
            if self.jobs().await.is_empty() && self.build_leases().await.is_empty() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!(
            "installed build jobs were not deleted: {:?}",
            self.jobs().await
        );
    }

    async fn latest(&self, job: &str) -> search_build::BuildCheckpoint {
        search_build::latest_checkpoint(self.store.as_ref(), &self.paths, job)
            .await
            .unwrap()
            .expect("a checkpoint")
    }

    fn reset(&self) {
        self.checkpoint(None);
        search_build::set_vector_disabled(&self.name, false);
    }
}

fn status(writer: &WriterSession) -> Option<SearchLsmStatus> {
    writer
        .current_manifest()
        .search_lsm
        .iter()
        .find(|state| state.kind == SearchLsmKind::Vector && state.index_name == "doc_emb")
        .map(|state| state.status)
}

/// `DOCS` documents flushed in batches and merged, then `doc_emb`
/// registered over them: a Building generation whose base is a node scan.
async fn building(namespace: &Namespace) -> WriterSession {
    let mut writer = namespace.open().await;
    for ordinal in 0..DOCS {
        writer
            .upsert_node("Doc", id(ordinal), &doc(ordinal))
            .unwrap();
        if ordinal % 100 == 99 {
            writer.commit_batch().await.unwrap();
            writer.flush(schema()).await.unwrap();
        }
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    writer
        .register_vector_index(descriptor(), false)
        .await
        .unwrap();
    writer.flush(schema()).await.unwrap();
    assert_eq!(status(&writer), Some(SearchLsmStatus::Building));
    writer
}

/// The same writes while the build is stopped, in every namespace compared.
async fn writes_during_the_stop(writer: &mut WriterSession) {
    writer
        .upsert_node("Doc", id(DOCS + 1), &doc(DOCS + 1))
        .unwrap();
    writer.upsert_node("Doc", id(3), &doc(DOCS + 2)).unwrap();
    writer.tombstone_node("Doc", id(5)).unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
}

/// The bytes of the installed V5 base of `doc_emb`.
async fn base_bytes(namespace: &Namespace, writer: &WriterSession) -> Vec<u8> {
    let manifest = writer.current_manifest();
    let state = manifest
        .search_lsm
        .iter()
        .find(|state| state.kind == SearchLsmKind::Vector && state.index_name == "doc_emb")
        .expect("generation");
    let base = state.segments.first().expect("a base segment");
    let descriptor = manifest
        .ssts
        .iter()
        .find(|descriptor| descriptor.id == base.sst_id)
        .expect("base descriptor");
    let path = Path::from(format!(
        "{}/{}",
        namespace.paths.namespace_prefix().as_ref(),
        descriptor.path
    ));
    namespace
        .store
        .get(&path)
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap()
        .to_vec()
}

/// Every neighbour of a few queries, exhaustively (k over the corpus).
async fn answers(writer: &WriterSession) -> Vec<(usize, NodeId, String)> {
    let mut out = Vec::new();
    for query in 0..4u64 {
        let found = writer
            .snapshot()
            .vector_search("doc_emb", &embedding(query * 37 + 1), 2_000, 2_000)
            .await
            .unwrap();
        assert!(!found.is_empty());
        for (node, score) in found {
            out.push((query as usize, node, format!("{score:.6}")));
        }
    }
    out.sort();
    out
}

/// An uninterrupted reference build (checkpoints off), with the same writes
/// landing between its prepare and its install.
async fn reference(name: &str) -> (Vec<u8>, Vec<(usize, NodeId, String)>) {
    let namespace = Namespace::new(name);
    search_build::disable_for(&namespace.name);
    let mut writer = building(&namespace).await;
    let prepared = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    writes_during_the_stop(&mut writer).await;
    writer.install_prepared_compaction(prepared).await.unwrap();
    assert_eq!(status(&writer), Some(SearchLsmStatus::Active));
    assert!(namespace.jobs().await.is_empty());
    let out = (
        base_bytes(&namespace, &writer).await,
        answers(&writer).await,
    );
    namespace.reset();
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stopped_vector_build_resumes_to_the_same_bytes_at_every_cut() {
    let (expected_bytes, expected_answers) = reference("ct2b-reference").await;
    for cut in [1u32, 2, 4, 9] {
        let namespace = Namespace::new(&format!("ct2b-cut-{cut}"));
        let before = search_build::counters(BuildKind::VectorBase);
        let mut writer = building(&namespace).await;
        namespace.checkpoint(Some(checkpoints(50, Some(cut))));
        let stopped = writer
            .compaction_basis()
            .prepare_search_bases(&schema())
            .await;
        assert!(
            matches!(stopped, Err(Error::Cancelled)),
            "{cut}: {stopped:?}"
        );
        let jobs = namespace.jobs().await;
        assert_eq!(jobs.len(), 1, "{cut}: one durable job");
        let checkpoint = namespace.latest(&jobs[0]).await;
        assert_eq!(checkpoint.kind, BuildKind::VectorBase);
        assert!(checkpoint.rows_scanned > 0 && checkpoint.rows_scanned < DOCS);
        assert!(!checkpoint.scan_complete);
        assert!(checkpoint.runs.is_empty());
        assert!(!checkpoint.docs.is_empty(), "the spool is durable");
        let counters = checkpoint.vector.as_ref().expect("collector counters");
        assert_eq!(counters.dim, Some(DIM as u32));
        assert!(counters.input_rows > 0);
        assert_eq!(namespace.build_leases().await.len(), 1);

        writes_during_the_stop(&mut writer).await;
        drop(writer);
        let mut writer = namespace.open().await;
        namespace.checkpoint(Some(checkpoints(50, None)));
        let prepared = writer
            .compaction_basis()
            .prepare_search_bases(&schema())
            .await
            .unwrap();
        writer.install_prepared_compaction(prepared).await.unwrap();
        assert_eq!(status(&writer), Some(SearchLsmStatus::Active));
        let after = search_build::counters(BuildKind::VectorBase);
        assert!(after.resumed > before.resumed, "{cut}: resumed");
        assert!(after.completed > before.completed, "{cut}: completed");
        assert_eq!(
            base_bytes(&namespace, &writer).await,
            expected_bytes,
            "{cut}: byte-identical base"
        );
        assert_eq!(answers(&writer).await, expected_answers, "{cut}");
        namespace.wait_no_jobs().await;
        namespace.reset();
    }
}

/// A stop after the scan finished (during the final partitioning, the upload
/// or before the install): the resume reads no Nodes SST at all.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_build_stopped_after_its_scan_resumes_without_reading_the_corpus() {
    let (expected_bytes, expected_answers) = reference("ct2b-reference-end").await;
    let namespace = Namespace::new("ct2b-after-scan");
    let mut writer = building(&namespace).await;
    namespace.checkpoint(Some(checkpoints(50, None)));
    let prepared = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    // The process dies before the install.
    drop(prepared);
    let jobs = namespace.jobs().await;
    assert_eq!(jobs.len(), 1);
    assert!(namespace.latest(&jobs[0]).await.scan_complete);
    writes_during_the_stop(&mut writer).await;
    drop(writer);

    let mut writer = namespace.open().await;
    namespace.counting.take_log();
    let prepared = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    let sst_reads = namespace
        .counting
        .take_log()
        .into_iter()
        .filter_map(|op| match op {
            Op::Get(path) if path.contains("/sst/") => Some(path),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(
        !sst_reads.iter().any(|path| path.contains("-nodes")),
        "a completed scan reads no Nodes SST again: {sst_reads:?}"
    );
    writer.install_prepared_compaction(prepared).await.unwrap();
    assert_eq!(base_bytes(&namespace, &writer).await, expected_bytes);
    assert_eq!(answers(&writer).await, expected_answers);
    namespace.wait_no_jobs().await;
    namespace.reset();
}

/// Differential: `NAMIDB_VECTOR_BUILD_CHECKPOINT=0` writes nothing durable,
/// and a build that checkpoints often without stopping emits the same bytes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vector_checkpoints_off_keep_the_previous_behaviour() {
    let off = Namespace::new("ct2b-off");
    let on = Namespace::new("ct2b-on");
    off.checkpoint(Some(checkpoints(25, None)));
    search_build::set_vector_disabled(&off.name, true);
    on.checkpoint(Some(checkpoints(25, None)));
    let before = search_build::counters(BuildKind::VectorBase);

    let mut writer_off = building(&off).await;
    let prepared = writer_off
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    assert!(off.jobs().await.is_empty());
    assert!(off.build_leases().await.is_empty());
    writer_off
        .install_prepared_compaction(prepared)
        .await
        .unwrap();
    assert!(off.jobs().await.is_empty());
    assert!(off.build_leases().await.is_empty());

    let mut writer_on = building(&on).await;
    let prepared = writer_on
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    assert_eq!(on.jobs().await.len(), 1, "the build checkpointed");
    writer_on
        .install_prepared_compaction(prepared)
        .await
        .unwrap();
    assert!(
        search_build::counters(BuildKind::VectorBase).checkpoints_written
            >= before.checkpoints_written + 10
    );
    on.wait_no_jobs().await;
    assert_eq!(
        base_bytes(&on, &writer_on).await,
        base_bytes(&off, &writer_off).await
    );
    assert_eq!(answers(&writer_on).await, answers(&writer_off).await);
    off.reset();
    on.reset();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_vector_job_with_a_damaged_slice_is_rebuilt_from_scratch() {
    let namespace = Namespace::new("ct2b-damaged");
    let mut writer = building(&namespace).await;
    namespace.checkpoint(Some(checkpoints(50, Some(3))));
    assert!(matches!(
        writer
            .compaction_basis()
            .prepare_search_bases(&schema())
            .await,
        Err(Error::Cancelled)
    ));
    let job = namespace.jobs().await.remove(0);
    let checkpoint = namespace.latest(&job).await;
    let slice = checkpoint.docs.last().expect("a spool slice").clone();
    // Same length, other bytes.
    namespace
        .store
        .put(
            &namespace.paths.build_chunk(&job, &slice.name),
            PutPayload::from(vec![0u8; slice.len as usize]),
        )
        .await
        .unwrap();
    let before = search_build::counters(BuildKind::VectorBase);
    namespace.checkpoint(Some(checkpoints(50, None)));
    let prepared = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    let after = search_build::counters(BuildKind::VectorBase);
    assert!(
        after.discarded > before.discarded,
        "the damaged job is dropped"
    );
    assert_eq!(after.resumed, before.resumed);
    writer.install_prepared_compaction(prepared).await.unwrap();
    assert_eq!(status(&writer), Some(SearchLsmStatus::Active));
    namespace.wait_no_jobs().await;

    let reference_ns = Namespace::new("ct2b-damaged-ref");
    search_build::disable_for(&reference_ns.name);
    let mut reference = building(&reference_ns).await;
    let prepared = reference
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    reference
        .install_prepared_compaction(prepared)
        .await
        .unwrap();
    assert_eq!(
        base_bytes(&namespace, &writer).await,
        base_bytes(&reference_ns, &reference).await
    );
    namespace.reset();
    reference_ns.reset();
}

/// Gate F4: a job another engine made obsolete (it built and installed the
/// index itself, as 3.5.5 does after a rollback) is deleted with its lease by
/// the open sweep; a resumable one is kept; a store without builds pays two
/// LISTs.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_open_sweep_deletes_jobs_no_build_can_resume() {
    let namespace = Namespace::new("ct2b-open-sweep");
    let mut writer = building(&namespace).await;

    // Nothing in flight: two LISTs, nothing else.
    namespace.counting.take_log();
    let sweep = search_build::sweep_dead_jobs(writer.manifest_store(), 64)
        .await
        .unwrap();
    assert_eq!(sweep, search_build::DeadJobSweep::default());
    let log = namespace.counting.take_log();
    assert_eq!(log.len(), 2, "{log:?}");
    assert!(log.iter().all(|op| matches!(op, Op::List(_))), "{log:?}");

    namespace.checkpoint(Some(checkpoints(50, Some(2))));
    assert!(matches!(
        writer
            .compaction_basis()
            .prepare_search_bases(&schema())
            .await,
        Err(Error::Cancelled)
    ));
    assert_eq!(namespace.jobs().await.len(), 1);
    // A resumable job is kept.
    let sweep = search_build::sweep_dead_jobs(writer.manifest_store(), 64)
        .await
        .unwrap();
    assert_eq!((sweep.jobs_listed, sweep.jobs_kept), (1, 1), "{sweep:?}");
    assert_eq!(sweep.objects_deleted, 0);
    assert_eq!(namespace.jobs().await.len(), 1);
    // A young lease without any job is not judged yet.
    namespace
        .store
        .put(
            &namespace
                .paths
                .build_pin_object("0123456789abcdef0123456789abcdef"),
            PutPayload::from_static(b"{}"),
        )
        .await
        .unwrap();

    // Another engine without checkpoints builds and installs the index.
    search_build::disable_for(&namespace.name);
    let prepared = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    writer.install_prepared_compaction(prepared).await.unwrap();
    assert_eq!(status(&writer), Some(SearchLsmStatus::Active));
    assert_eq!(
        namespace.jobs().await.len(),
        1,
        "the stale job stays behind"
    );

    let sweep = search_build::sweep_dead_jobs(writer.manifest_store(), 64)
        .await
        .unwrap();
    assert_eq!(sweep.jobs_reclaimed, 1, "{sweep:?}");
    assert!(sweep.objects_deleted >= 2, "{sweep:?}");
    assert_eq!(sweep.leases_deleted, 1, "{sweep:?}");
    assert_eq!(
        search_build::OpenSweepOutcome::of(&sweep),
        search_build::OpenSweepOutcome::Reclaimed
    );
    assert!(namespace.jobs().await.is_empty());
    assert_eq!(
        namespace.build_leases().await.len(),
        1,
        "only the young orphan lease is left"
    );
    let again = search_build::sweep_dead_jobs(writer.manifest_store(), 64)
        .await
        .unwrap();
    assert_eq!(again.jobs_reclaimed + again.objects_deleted, 0, "{again:?}");
    namespace.reset();
}

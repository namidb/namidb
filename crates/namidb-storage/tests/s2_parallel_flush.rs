//! 3.7 S2: a flush built on the pool writes what the serial flush writes.
//!
//! Two namespaces receive exactly the same writes (random memtables with
//! multi-label nodes, unique, equality and composite indexed properties,
//! vectors, full-text bodies, binary and list properties, tombstones, edges
//! with declared and ad-hoc properties, a relationship index and parallel
//! relationships). One is flushed by the 3.6 serial build
//! (`NAMIDB_FLUSH_BUILD_THREADS=1`), the other by the pool. After every flush:
//!
//! - the flush added the same SSTs (kind, scope, level) with the same
//!   descriptors, apart from their fresh UUIDs and `created_at`;
//! - every object of every new SST (body, bloom, unique/equality/composite/
//!   label/relationship/parallel sidecars, exact locator, property pages,
//!   edge point index) has the same bytes once the UUID is mapped;
//! - label scans, edge scans and vector and full-text answers are equal.
//!
//! Then both namespaces compact and are read again, a background flush with
//! commits landing while it builds installs the same way, and a flush whose
//! uploads fail leaves the manifest as it was and loses nothing on reopen.
#![cfg(all(feature = "vector-index", feature = "text-index"))]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use futures::stream::{BoxStream, StreamExt};
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{
    DataType, EdgeTypeDef, IndexDef, LabelDef, PropertyDef, Schema, SchemaBuilder,
};
use namidb_core::value::Value;
use namidb_storage::flush_pool::{
    flush_build_peak_threads, set_deterministic_sst_ids_for_tests,
    set_flush_build_threads_for_tests,
};
use namidb_storage::manifest::{
    SstDescriptor, TextIndexDescriptor, VectorIndexDescriptor, VectorMetric, VectorQuantization,
};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const DIM: u32 = 8;

/// The pool size is process-wide: the tests run one at a time.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn init() {
    // Small node chunks, so the node body is built from many chunks in
    // parallel. Read once per process, before the first flush.
    std::env::set_var("NAMIDB_COMPACTION_MERGE_CHUNK_BYTES", "4096");
}

fn schema() -> Schema {
    let mut schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Person".into(),
            properties: vec![
                PropertyDef::new("key", DataType::Utf8, true)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("age", DataType::Int64, true)
                    .unwrap()
                    .with_indexed(true),
                PropertyDef::new("city", DataType::Utf8, true)
                    .unwrap()
                    .with_indexed(true),
            ],
        })
        .unwrap()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![
                PropertyDef::new("embedding", DataType::FloatVector { dim: DIM }, true).unwrap(),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                PropertyDef::new("ordinal", DataType::Int64, true)
                    .unwrap()
                    .with_indexed(true),
            ],
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "RATED".into(),
            src_label: "Person".into(),
            dst_label: "Doc".into(),
            properties: vec![PropertyDef::new("score", DataType::Int64, true).unwrap()],
        })
        .unwrap()
        .build();
    schema.indexes.push(IndexDef {
        name: "idx_Person_city_age".into(),
        label: "Person".into(),
        properties: vec!["city".into(), "age".into()],
    });
    schema
}

fn id(kind: u8, n: u64) -> NodeId {
    let mut bytes = [0u8; 16];
    bytes[0] = kind;
    bytes[8..].copy_from_slice(&n.to_be_bytes());
    NodeId::from_uuid(uuid::Uuid::from_bytes(bytes))
}

#[derive(Clone, Debug)]
enum Op {
    Node(Vec<String>, NodeId, NodeWriteRecord),
    DeleteNode(NodeId),
    Edge(String, NodeId, NodeId, EdgeWriteRecord),
    /// `CREATE` of one more relationship of the pair (parallel rows).
    CreateEdge(String, NodeId, NodeId, EdgeWriteRecord),
    DeleteEdge(String, NodeId, NodeId),
}

const CITIES: [&str; 5] = ["Quito", "Lima", "Cuenca", "Málaga", "Zürich"];

fn person(rng: &mut ChaCha8Rng, n: u64, version: u64) -> NodeWriteRecord {
    let mut properties = BTreeMap::from([
        ("key".to_string(), Value::Str(format!("p-{n:06}"))),
        ("age".to_string(), Value::I64(rng.gen_range(18..90))),
        (
            "city".to_string(),
            Value::Str(CITIES[rng.gen_range(0..CITIES.len())].to_string()),
        ),
        ("v".to_string(), Value::I64(version as i64)),
    ]);
    if rng.gen_bool(0.3) {
        properties.insert(
            "blob".into(),
            Value::Bytes((0..rng.gen_range(1..64)).map(|_| rng.gen()).collect()),
        );
    }
    if rng.gen_bool(0.3) {
        properties.insert(
            "scores".into(),
            Value::List(
                (0..rng.gen_range(1..6))
                    .map(|i| Value::F64(i as f64 * 0.5))
                    .collect(),
            ),
        );
    }
    if rng.gen_bool(0.2) {
        properties.insert(
            "note".into(),
            Value::Str("señal — 😀 ".repeat(rng.gen_range(1..40))),
        );
    }
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn doc(rng: &mut ChaCha8Rng, n: u64) -> NodeWriteRecord {
    let embedding: Vec<f32> = (0..DIM).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
    let words = ["alpha", "beta", "gamma", "delta", "río", "montaña"];
    let body: Vec<&str> = (0..rng.gen_range(1..12))
        .map(|_| words[rng.gen_range(0..words.len())])
        .collect();
    NodeWriteRecord {
        properties: BTreeMap::from([
            ("embedding".to_string(), Value::Vec(embedding)),
            ("body".to_string(), Value::Str(body.join(" "))),
            ("ordinal".to_string(), Value::I64(n as i64)),
        ]),
        schema_version: 1,
        ..Default::default()
    }
}

fn edge_record(rng: &mut ChaCha8Rng, declared: bool) -> EdgeWriteRecord {
    let mut properties = BTreeMap::new();
    if declared {
        properties.insert("score".to_string(), Value::I64(rng.gen_range(0..5)));
    } else {
        properties.insert("since".to_string(), Value::I64(rng.gen_range(1990..2026)));
    }
    if rng.gen_bool(0.3) {
        properties.insert(
            "tag".to_string(),
            Value::Str(format!("t{}", rng.gen_range(0..9))),
        );
    }
    EdgeWriteRecord {
        properties,
        schema_version: 1,
    }
}

/// One round of writes. `persons`/`docs` are the ids written so far.
fn round(
    rng: &mut ChaCha8Rng,
    persons: &mut Vec<u64>,
    docs: &mut Vec<u64>,
    next: &mut u64,
) -> Vec<Op> {
    let mut ops = Vec::new();
    for _ in 0..rng.gen_range(20..260) {
        *next += 1;
        let n = *next;
        if rng.gen_bool(0.55) {
            let mut labels = vec!["Person".to_string()];
            if rng.gen_bool(0.1) {
                labels.push("Doc".to_string());
            }
            ops.push(Op::Node(labels, id(1, n), person(rng, n, 0)));
            persons.push(n);
        } else {
            ops.push(Op::Node(vec!["Doc".to_string()], id(2, n), doc(rng, n)));
            docs.push(n);
        }
    }
    // Updates and deletes of earlier nodes (often already flushed).
    for _ in 0..rng.gen_range(0..40) {
        if persons.is_empty() {
            break;
        }
        let n = persons[rng.gen_range(0..persons.len())];
        if rng.gen_bool(0.2) {
            ops.push(Op::DeleteNode(id(1, n)));
        } else {
            ops.push(Op::Node(
                vec!["Person".to_string()],
                id(1, n),
                person(rng, n, 1),
            ));
        }
    }
    if persons.len() >= 2 && !docs.is_empty() {
        for _ in 0..rng.gen_range(10..300) {
            let a = id(1, persons[rng.gen_range(0..persons.len())]);
            let b = id(1, persons[rng.gen_range(0..persons.len())]);
            let d = id(2, docs[rng.gen_range(0..docs.len())]);
            match rng.gen_range(0..10) {
                0..=2 => ops.push(Op::Edge("KNOWS".into(), a, b, edge_record(rng, false))),
                3..=4 => ops.push(Op::Edge("RATED".into(), a, d, edge_record(rng, true))),
                5..=7 => {
                    // Parallel relationships: one to three on the same pair.
                    for _ in 0..rng.gen_range(1..4) {
                        ops.push(Op::CreateEdge("LINK".into(), a, b, edge_record(rng, false)));
                    }
                }
                8 => ops.push(Op::DeleteEdge("KNOWS".into(), a, b)),
                _ => ops.push(Op::DeleteEdge("LINK".into(), a, b)),
            }
        }
    }
    ops
}

async fn apply(writer: &mut WriterSession, ops: &[Op]) {
    for op in ops {
        match op {
            Op::Node(labels, node, record) => {
                writer
                    .upsert_node_with_labels(labels.iter().cloned(), *node, record)
                    .unwrap();
            }
            Op::DeleteNode(node) => {
                writer.tombstone_node("Person", *node).unwrap();
            }
            Op::Edge(edge_type, a, b, record) => {
                writer
                    .upsert_edge(edge_type.clone(), *a, *b, record)
                    .unwrap();
            }
            Op::CreateEdge(edge_type, a, b, record) => {
                writer
                    .create_edge(edge_type, *a, *b, record, false)
                    .await
                    .unwrap();
            }
            Op::DeleteEdge(edge_type, a, b) => {
                writer.tombstone_edge(edge_type.clone(), *a, *b).unwrap();
            }
        }
    }
    writer.commit_batch().await.unwrap();
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

async fn open(store: Arc<dyn ObjectStore>, ns: &NamespacePaths) -> WriterSession {
    let mut writer = WriterSession::open(store, ns.clone()).await.unwrap();
    writer
        .register_vector_index(
            VectorIndexDescriptor {
                name: "doc_emb".into(),
                label: "Doc".into(),
                property: "embedding".into(),
                dim: DIM,
                metric: VectorMetric::Cosine,
                r: 16,
                l_build: 32,
                alpha: 1.2,
                quantization: VectorQuantization::None,
            },
            false,
        )
        .await
        .unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
            false,
        )
        .await
        .unwrap();
    writer
        .create_relationship_index_named(Some("knows_since"), "KNOWS", "since", false)
        .await
        .unwrap();
    writer
}

/// Everything a reader can see, rendered.
async fn reads(writer: &WriterSession) -> String {
    let snapshot = writer.snapshot();
    let mut out = String::new();
    for label in ["Person", "Doc"] {
        let mut rows: Vec<String> = snapshot
            .scan_label(label)
            .await
            .unwrap()
            .iter()
            .map(|n| format!("{:?}|{:?}|{:?}", n.id, n.labels, n.properties))
            .collect();
        rows.sort();
        out.push_str(&format!("{label}:{}\n", rows.join(";")));
    }
    for edge_type in ["KNOWS", "RATED", "LINK"] {
        let mut rows: Vec<String> = snapshot
            .scan_edge_type(edge_type)
            .await
            .unwrap()
            .iter()
            .map(|e| format!("{:?}>{:?}#{}|{:?}", e.src, e.dst, e.ordinal, e.properties))
            .collect();
        rows.sort();
        out.push_str(&format!("{edge_type}:{}\n", rows.join(";")));
    }
    let probe: Vec<f32> = (0..DIM).map(|i| (i as f32 * 0.37).sin()).collect();
    if let Some((hits, _)) = snapshot
        .try_vector_search_with_point_count("doc_emb", &probe, 5, 64)
        .await
        .unwrap()
    {
        out.push_str(&format!("vector:{hits:?}\n"));
    }
    if let Some(mut hits) = snapshot
        .text_search(
            "doc_ft",
            "Doc",
            &namidb_storage::text::parse_query("alpha"),
            None,
        )
        .await
        .unwrap()
    {
        hits.sort_by_key(|h| h.0);
        out.push_str(&format!("text:{hits:?}\n"));
    }
    for key in ["p-000003", "p-000010", "p-000077"] {
        let hit = snapshot
            .lookup_node_by_property("Person", "key", key)
            .await
            .unwrap()
            .map(|n| n.id);
        out.push_str(&format!("unique {key}:{hit:?}\n"));
    }
    out
}

fn assert_same(left: &str, right: &str, what: &str) {
    if left != right {
        let l: BTreeSet<&str> = left.split(['\n', ';']).collect();
        let r: BTreeSet<&str> = right.split(['\n', ';']).collect();
        let only_l: Vec<&&str> = l.difference(&r).take(8).collect();
        let only_r: Vec<&&str> = r.difference(&l).take(8).collect();
        panic!("{what}: only before {only_l:?} only after {only_r:?}");
    }
}

fn sort_key(d: &SstDescriptor) -> String {
    format!("{:?}|{}|{:?}", d.kind, d.scope, d.level)
}

fn replace_all(haystack: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    assert_eq!(from.len(), to.len());
    let mut out = haystack.to_vec();
    let mut i = 0;
    while i + from.len() <= out.len() {
        if &out[i..i + from.len()] == from {
            out[i..i + from.len()].copy_from_slice(to);
            i += from.len();
        } else {
            i += 1;
        }
    }
    out
}

/// `bytes` of SST `from` with every form of its UUID replaced by `to`'s.
fn map_id(bytes: &[u8], from: &uuid::Uuid, to: &uuid::Uuid) -> Vec<u8> {
    let out = replace_all(bytes, from.as_bytes(), to.as_bytes());
    let out = replace_all(
        &out,
        from.simple().to_string().as_bytes(),
        to.simple().to_string().as_bytes(),
    );
    replace_all(
        &out,
        from.hyphenated().to_string().as_bytes(),
        to.hyphenated().to_string().as_bytes(),
    )
}

/// Objects of SST `sst` (every object whose name carries its UUID), by
/// name with the UUID mapped to `to`.
async fn sst_objects(
    store: &Arc<dyn ObjectStore>,
    ns: &NamespacePaths,
    sst: &uuid::Uuid,
    to: &uuid::Uuid,
) -> BTreeMap<String, Vec<u8>> {
    let hex = sst.simple().to_string();
    let prefix = ns.namespace_prefix();
    let listed: Vec<ObjectMeta> = store
        .list(Some(&prefix))
        .map(|meta| meta.unwrap())
        .collect()
        .await;
    let mut out = BTreeMap::new();
    for meta in listed {
        let name = meta.location.filename().unwrap_or_default().to_string();
        if !name.contains(&hex) {
            continue;
        }
        let bytes = store
            .get(&meta.location)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let mapped = String::from_utf8(map_id(name.as_bytes(), sst, to)).unwrap();
        out.insert(mapped, map_id(&bytes, sst, to));
    }
    out
}

fn descriptor_json(d: &SstDescriptor, to: &uuid::Uuid) -> String {
    let mut value = serde_json::to_value(d).unwrap();
    value.as_object_mut().unwrap().remove("created_at");
    String::from_utf8(map_id(value.to_string().as_bytes(), &d.id, to)).unwrap()
}

struct Side {
    store: Arc<dyn ObjectStore>,
    ns: NamespacePaths,
    writer: WriterSession,
    threads: usize,
}

impl Side {
    fn ids(&self) -> BTreeSet<uuid::Uuid> {
        self.writer
            .current_manifest()
            .ssts
            .iter()
            .map(|d| d.id)
            .collect()
    }

    /// Flush with SST ids derived from `clock_ms` (the same on both sides),
    /// so the two sides' objects compare byte for byte.
    async fn flush(&mut self, clock_ms: u64) {
        set_flush_build_threads_for_tests(Some(self.threads));
        set_deterministic_sst_ids_for_tests(Some(clock_ms));
        let flushed = self.writer.flush(schema()).await;
        set_deterministic_sst_ids_for_tests(None);
        set_flush_build_threads_for_tests(None);
        flushed.unwrap();
    }

    fn added(&self, before: &BTreeSet<uuid::Uuid>) -> Vec<SstDescriptor> {
        let mut added: Vec<SstDescriptor> = self
            .writer
            .current_manifest()
            .ssts
            .iter()
            .filter(|d| !before.contains(&d.id))
            .filter(|d| {
                matches!(
                    d.kind,
                    namidb_storage::manifest::SstKind::Nodes
                        | namidb_storage::manifest::SstKind::EdgesFwd
                        | namidb_storage::manifest::SstKind::EdgesInv
                )
            })
            .cloned()
            .collect();
        added.sort_by_key(sort_key);
        added
    }
}

/// The SSTs the last flush added on each side are the same objects.
async fn same_flush(
    serial: &Side,
    before_s: &BTreeSet<uuid::Uuid>,
    pooled: &Side,
    before_p: &BTreeSet<uuid::Uuid>,
) -> usize {
    let a = serial.added(before_s);
    let b = pooled.added(before_p);
    assert_eq!(
        a.iter().map(sort_key).collect::<Vec<_>>(),
        b.iter().map(sort_key).collect::<Vec<_>>(),
        "the flush added the same SSTs"
    );
    let mut objects = 0;
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.id, y.id, "deterministic ids of {}", sort_key(x));
        assert_eq!(
            descriptor_json(x, &x.id),
            descriptor_json(y, &x.id),
            "descriptor of {}",
            sort_key(x)
        );
        let ox = sst_objects(&serial.store, &serial.ns, &x.id, &x.id).await;
        let oy = sst_objects(&pooled.store, &pooled.ns, &y.id, &x.id).await;
        assert_eq!(
            ox.keys().collect::<Vec<_>>(),
            oy.keys().collect::<Vec<_>>(),
            "objects of {}",
            sort_key(x)
        );
        for (name, bytes) in &ox {
            assert!(
                oy[name] == *bytes,
                "object {name} of {} differs",
                sort_key(x)
            );
        }
        objects += ox.len();
    }
    objects
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pooled_flush_writes_what_the_serial_flush_writes() {
    let _guard = SERIAL.lock().await;
    init();
    let seeds: u64 = std::env::var("S2_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let mut compared_objects = 0;
    let mut compared_flushes = 0;
    let mut clock = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    for seed in 0..seeds {
        let mut rng = ChaCha8Rng::seed_from_u64(0x5200 + seed);
        let threads = 2 + (seed as usize % 5);
        let mut serial = {
            let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
            let ns = paths("s2");
            let writer = open(store.clone(), &ns).await;
            Side {
                store,
                ns,
                writer,
                threads: 1,
            }
        };
        let mut pooled = {
            let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
            let ns = paths("s2");
            let writer = open(store.clone(), &ns).await;
            Side {
                store,
                ns,
                writer,
                threads,
            }
        };
        let (mut persons, mut docs, mut next) = (Vec::new(), Vec::new(), 0u64);
        for _ in 0..rng.gen_range(2..5) {
            let ops = round(&mut rng, &mut persons, &mut docs, &mut next);
            apply(&mut serial.writer, &ops).await;
            apply(&mut pooled.writer, &ops).await;
            let (before_s, before_p) = (serial.ids(), pooled.ids());
            clock += 1;
            serial.flush(clock).await;
            pooled.flush(clock).await;
            compared_objects += same_flush(&serial, &before_s, &pooled, &before_p).await;
            compared_flushes += 1;
            assert_eq!(
                reads(&serial.writer).await,
                reads(&pooled.writer).await,
                "seed {seed}: reads after a flush"
            );
        }
        serial.writer.compact_l0(&schema()).await.unwrap();
        pooled.writer.compact_l0(&schema()).await.unwrap();
        assert_eq!(
            reads(&serial.writer).await,
            reads(&pooled.writer).await,
            "seed {seed}: reads after compaction"
        );
    }
    assert!(
        compared_objects > compared_flushes * 10,
        "{compared_objects} objects"
    );
    assert!(
        flush_build_peak_threads() >= 2,
        "the pool ran more than one thread"
    );
    eprintln!("s2: {compared_flushes} flushes, {compared_objects} objects identical");
}

/// The off-lock flush (the server's path) builds on the pool while commits
/// land; the install keeps them and a reopen replays nothing twice.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pooled_background_flush_installs_with_commits_landing() {
    let _guard = SERIAL.lock().await;
    init();
    let mut rng = ChaCha8Rng::seed_from_u64(77);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("s2bg");
    let mut writer = open(store.clone(), &ns).await;
    let (mut persons, mut docs, mut next) = (Vec::new(), Vec::new(), 0u64);
    let ops = round(&mut rng, &mut persons, &mut docs, &mut next);
    apply(&mut writer, &ops).await;
    writer.flush(schema()).await.unwrap();
    let ops = round(&mut rng, &mut persons, &mut docs, &mut next);
    apply(&mut writer, &ops).await;
    set_flush_build_threads_for_tests(Some(4));
    let ticket = writer
        .begin_background_flush()
        .await
        .unwrap()
        .expect("rows to flush");
    let build = tokio::spawn(ticket.build());
    // Commits land while the pool builds.
    let later = round(&mut rng, &mut persons, &mut docs, &mut next);
    apply(&mut writer, &later).await;
    let built = build.await.unwrap().unwrap();
    let installed = writer.install_background_flush(built).await.unwrap();
    set_flush_build_threads_for_tests(None);
    assert!(
        matches!(
            installed,
            namidb_storage::BackgroundFlushInstall::Installed(_)
        ),
        "{installed:?}"
    );
    let before = reads(&writer).await;
    drop(writer);
    let reopened = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    assert_eq!(
        reads(&reopened).await,
        before,
        "a reopen sees the same state"
    );
}

/// A store whose PUTs of SST objects fail after `allow` succeed.
struct FailingPuts {
    inner: Arc<dyn ObjectStore>,
    allow: AtomicUsize,
    armed: std::sync::atomic::AtomicBool,
}

impl fmt::Debug for FailingPuts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FailingPuts")
    }
}

impl fmt::Display for FailingPuts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FailingPuts")
    }
}

impl FailingPuts {
    /// Take one allowed PUT; false once none is left.
    fn take(&self) -> bool {
        let mut left = self.allow.load(Ordering::SeqCst);
        while left > 0 {
            match self
                .allow
                .compare_exchange(left, left - 1, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return true,
                Err(now) => left = now,
            }
        }
        false
    }

    fn check(&self, location: &Path) -> object_store::Result<()> {
        if self.armed.load(Ordering::SeqCst) && location.as_ref().contains("/sst/") && !self.take()
        {
            return Err(object_store::Error::Generic {
                store: "failing",
                source: "injected PUT failure".into(),
            });
        }
        Ok(())
    }
}

#[async_trait::async_trait]
impl ObjectStore for FailingPuts {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.check(location)?;
        self.inner.put_opts(location, payload, opts).await
    }
    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.check(location)?;
        self.inner.put_multipart_opts(location, opts).await
    }
    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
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

/// A pooled flush whose uploads fail part-way (a crash between the first
/// object and the manifest commit): the manifest is unchanged, the rows stay
/// in the memtable and WAL, a reopen (crash recovery) finds every committed
/// row, and the next flush installs them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pooled_flush_failing_part_way_loses_nothing() {
    let _guard = SERIAL.lock().await;
    init();
    for (threads, allow) in [(1usize, 0usize), (4, 0), (4, 1), (4, 3), (4, 7), (4, 12)] {
        let mut rng = ChaCha8Rng::seed_from_u64(900 + allow as u64);
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let failing = Arc::new(FailingPuts {
            inner: inner.clone(),
            allow: AtomicUsize::new(allow),
            armed: std::sync::atomic::AtomicBool::new(false),
        });
        let store: Arc<dyn ObjectStore> = failing.clone();
        let ns = paths("s2crash");
        let mut writer = open(store.clone(), &ns).await;
        let (mut persons, mut docs, mut next) = (Vec::new(), Vec::new(), 0u64);
        let ops = round(&mut rng, &mut persons, &mut docs, &mut next);
        apply(&mut writer, &ops).await;
        writer.flush(schema()).await.unwrap();
        let ops = round(&mut rng, &mut persons, &mut docs, &mut next);
        apply(&mut writer, &ops).await;
        let version = writer.manifest_version();
        let expected = reads(&writer).await;
        set_flush_build_threads_for_tests(Some(threads));
        failing.armed.store(true, Ordering::SeqCst);
        assert!(
            writer.flush(schema()).await.is_err(),
            "allow {allow}: the flush fails"
        );
        failing.armed.store(false, Ordering::SeqCst);
        set_flush_build_threads_for_tests(None);
        drop(writer);
        // Crash recovery: a new writer opens what the store holds.
        let mut reopened = WriterSession::open(store.clone(), ns.clone())
            .await
            .unwrap();
        assert!(reopened.manifest_version() >= version);
        assert_same(
            &expected,
            &reads(&reopened).await,
            &format!("threads {threads} allow {allow}: nothing lost"),
        );
        set_flush_build_threads_for_tests(Some(threads));
        reopened.flush(schema()).await.unwrap();
        set_flush_build_threads_for_tests(None);
        // The persisted vector graph (what `try_vector_search` answers from)
        // gains the flushed documents; everything else must be unchanged.
        let no_vector = |text: &str| {
            text.lines()
                .filter(|line| !line.starts_with("vector:"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert_same(
            &no_vector(&expected),
            &no_vector(&reads(&reopened).await),
            &format!("threads {threads} allow {allow}: after the next flush"),
        );
    }
}

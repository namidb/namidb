//! Cold property lookups over a label spread across several node SSTs probe
//! every SST's sidecar concurrently, with the same answers as the serial
//! loop (`NAMIDB_LOOKUP_PROBE_FANOUT=1`).
//!
//! A store whose every GET takes a fixed latency counts the requests and
//! the most in flight at once; the elapsed time over that latency is the
//! number of dependent rounds a cold lookup paid. Each mode reads a fresh
//! namespace on its own store with no logical caches attached, so nothing
//! one mode read is warm for the other.
//!
//! One test function: it forces the process-wide fan-out override.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value;
use namidb_storage::manifest::ManifestStore;
use namidb_storage::memtable::Memtable;
use namidb_storage::read::Snapshot;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

const LATENCY: Duration = Duration::from_millis(25);
const SSTS: usize = 6;
const PER_SST: usize = 12;

#[derive(Debug)]
struct SlowStore {
    inner: InMemory,
    slow: std::sync::atomic::AtomicBool,
    gets: AtomicUsize,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
}

impl SlowStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: InMemory::new(),
            slow: std::sync::atomic::AtomicBool::new(false),
            gets: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
        })
    }

    fn reset(&self) {
        self.gets.store(0, Ordering::SeqCst);
        self.max_in_flight.store(0, Ordering::SeqCst);
    }
}

impl fmt::Display for SlowStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SlowStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for SlowStore {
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
        if !self.slow.load(Ordering::SeqCst) {
            return self.inner.get_opts(location, options).await;
        }
        self.gets.fetch_add(1, Ordering::SeqCst);
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(LATENCY).await;
        let result = self.inner.get_opts(location, options).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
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
            name: "Person".into(),
            properties: vec![
                PropertyDef::new("uid", DataType::Utf8, false)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("team", DataType::Utf8, false)
                    .unwrap()
                    .with_indexed(true),
            ],
        })
        .unwrap()
        .build()
}

fn person(uid: &str, team: &str) -> NodeWriteRecord {
    let mut props: BTreeMap<String, Value> = BTreeMap::new();
    props.insert("uid".into(), Value::Str(uid.into()));
    props.insert("team".into(), Value::Str(team.into()));
    NodeWriteRecord {
        properties: props,
        schema_version: 1,
        ..Default::default()
    }
}

/// Everything the four lookups answer, as comparable ids.
#[derive(Debug, PartialEq, Eq)]
struct Answers {
    unique: Option<NodeId>,
    unique_missing: Option<NodeId>,
    equality: Vec<NodeId>,
    batch_unique: Vec<Option<NodeId>>,
    batch_multi: Vec<Vec<NodeId>>,
}

/// Rounds (elapsed over the store latency), GETs and most in flight.
#[derive(Debug, Clone, Copy)]
struct Cost {
    rounds: f64,
    gets: usize,
    max_in_flight: usize,
}

async fn run(fanout: usize) -> (Answers, Vec<Cost>, BTreeMap<String, NodeId>) {
    // A cold process: nothing it reads was uploaded by itself (3.6 r4-uniq).
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let slow = SlowStore::new();
    let store: Arc<dyn ObjectStore> = slow.clone();
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("cold-lookup-{fanout}")).unwrap(),
    );
    let mut writer = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();
    let mut ids = BTreeMap::new();
    for sst in 0..SSTS {
        for row in 0..PER_SST {
            let uid = format!("u-{sst}-{row}");
            let id = NodeId::new();
            writer
                .upsert_node("Person", id, &person(&uid, &format!("t{}", row % 3)))
                .unwrap();
            ids.insert(uid, id);
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
    }
    let manifest = ManifestStore::new(store.clone(), paths.clone())
        .load_current()
        .await
        .unwrap();
    assert!(
        manifest.manifest.ssts.len() >= SSTS,
        "one node SST per flush"
    );
    drop(writer);

    namidb_storage::cold_path::set_lookup_probe_fanout_for_tests(Some(fanout));
    let empty = Memtable::new();
    let view = empty.snapshot_view();
    let mut costs = Vec::new();
    slow.slow.store(true, Ordering::SeqCst);
    // A fresh snapshot per lookup shape: no pinned sources carried over.
    let measure = |costs: &mut Vec<Cost>, started: Instant| {
        costs.push(Cost {
            rounds: started.elapsed().as_secs_f64() / LATENCY.as_secs_f64(),
            gets: slow.gets.load(Ordering::SeqCst),
            max_in_flight: slow.max_in_flight.load(Ordering::SeqCst),
        });
        slow.reset();
    };

    let snapshot = Snapshot::new(manifest.clone(), &view, store.clone(), paths.clone());
    let started = Instant::now();
    let unique = snapshot
        .lookup_node_by_property("Person", "uid", "u-2-5")
        .await
        .unwrap()
        .map(|view| view.id);
    measure(&mut costs, started);
    let unique_missing = snapshot
        .lookup_node_by_property("Person", "uid", "absent")
        .await
        .unwrap()
        .map(|view| view.id);
    slow.reset();

    let snapshot = Snapshot::new(manifest.clone(), &view, store.clone(), paths.clone());
    let started = Instant::now();
    let mut equality: Vec<NodeId> = snapshot
        .lookup_nodes_by_property("Person", "team", "t1")
        .await
        .unwrap()
        .into_iter()
        .map(|view| view.id)
        .collect();
    equality.sort();
    measure(&mut costs, started);

    let snapshot = Snapshot::new(manifest.clone(), &view, store.clone(), paths.clone());
    let wanted: Vec<String> = ["u-0-1", "u-5-11", "absent", "u-3-0", "u-0-1"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let started = Instant::now();
    let batch_unique = snapshot
        .batch_lookup_nodes_by_property("Person", "uid", &wanted)
        .await
        .unwrap()
        .into_iter()
        .map(|view| view.map(|view| view.id))
        .collect();
    measure(&mut costs, started);

    let snapshot = Snapshot::new(manifest.clone(), &view, store.clone(), paths.clone());
    let teams: Vec<String> = ["t0", "t2", "none"].iter().map(|s| s.to_string()).collect();
    let started = Instant::now();
    let batch_multi = snapshot
        .batch_lookup_nodes_by_property_multi("Person", "team", &teams)
        .await
        .unwrap()
        .into_iter()
        .map(|group| group.into_iter().map(|view| view.id).collect())
        .collect();
    measure(&mut costs, started);
    namidb_storage::cold_path::set_lookup_probe_fanout_for_tests(None);
    (
        Answers {
            unique,
            unique_missing,
            equality,
            batch_unique,
            batch_multi,
        },
        costs,
        ids,
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cold_lookups_probe_sidecars_concurrently_with_serial_answers() {
    let before = namidb_storage::cold_path::stats();
    let (serial, serial_cost, serial_ids) = run(1).await;
    let (concurrent, concurrent_cost, concurrent_ids) = run(16).await;
    let after = namidb_storage::cold_path::stats();
    eprintln!("serial {serial_cost:?}\nconcurrent {concurrent_cost:?}");

    // Same answers (ids differ per run: map them back to keys).
    let key_of = |ids: &BTreeMap<String, NodeId>, id: NodeId| {
        ids.iter()
            .find(|(_, candidate)| **candidate == id)
            .map(|(key, _)| key.clone())
            .unwrap()
    };
    let keys = |answers: &Answers, ids: &BTreeMap<String, NodeId>| {
        let mut equality: Vec<String> =
            answers.equality.iter().map(|id| key_of(ids, *id)).collect();
        equality.sort();
        (
            answers.unique.map(|id| key_of(ids, id)),
            answers.unique_missing.map(|id| key_of(ids, id)),
            equality,
            answers
                .batch_unique
                .iter()
                .map(|id| id.map(|id| key_of(ids, id)))
                .collect::<Vec<_>>(),
            answers
                .batch_multi
                .iter()
                .map(|group| {
                    let mut group: Vec<String> = group.iter().map(|id| key_of(ids, *id)).collect();
                    group.sort();
                    group
                })
                .collect::<Vec<_>>(),
        )
    };
    let serial_keys = keys(&serial, &serial_ids);
    assert_eq!(serial_keys, keys(&concurrent, &concurrent_ids));
    assert_eq!(serial_keys.0.as_deref(), Some("u-2-5"));
    assert_eq!(serial_keys.1, None);
    assert_eq!(serial_keys.2.len(), SSTS * PER_SST / 3, "every t1 row");
    assert_eq!(
        serial_keys.3,
        vec![
            Some("u-0-1".to_string()),
            Some("u-5-11".to_string()),
            None,
            Some("u-3-0".to_string()),
            Some("u-0-1".to_string()),
        ]
    );
    assert_eq!(serial_keys.4[0].len(), SSTS * PER_SST / 3);
    assert!(serial_keys.4[2].is_empty());

    // The unique lookup: serial pays dependent rounds per SST, concurrent a
    // few for all of them, with no more requests.
    let (s, c) = (serial_cost[0], concurrent_cost[0]);
    assert!(s.gets > 0, "the lookup read the store cold: {s:?}");
    assert!(c.gets <= s.gets, "{c:?} vs {s:?}");
    assert!(c.max_in_flight > s.max_in_flight, "{c:?} vs {s:?}");
    assert!(
        c.rounds * 2.0 <= s.rounds,
        "unique lookup rounds: serial {:.1}, concurrent {:.1}",
        s.rounds,
        c.rounds
    );
    // The other shapes never cost more rounds than serially.
    for (s, c) in serial_cost.iter().zip(&concurrent_cost).skip(1) {
        assert!(c.rounds <= s.rounds + 1.0, "{c:?} vs {s:?}");
        assert!(c.gets <= s.gets, "{c:?} vs {s:?}");
    }
    assert!(after.lookup_probes_concurrent > before.lookup_probes_concurrent);
    assert!(after.lookup_probes_serial > before.lookup_probes_serial);
}

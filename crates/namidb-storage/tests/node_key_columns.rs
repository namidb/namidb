//! Node key columns (`.npp` format 2, storage format 4, 3.7) under a
//! randomized workload: node SSTs written with key columns on and off in the
//! same namespace (a mixed store), properties that change type or appear
//! later, explicit nulls, long strings, tombstones, unflushed writes,
//! compactions, restarts and explicit rewrites in both directions. Every
//! read is checked three ways: the whole-record read against a model of the
//! acknowledged writes, and the projected read (key columns on, then off)
//! against the whole read. The storage-format stamp is checked to require
//! format 4 exactly while a key-column SST is referenced, so a 3.6 reader
//! refuses the namespace then and opens it again once every SST is rewritten
//! without key columns.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::{NamespaceId, NodeId, Schema, Value};
use namidb_storage::format::{ensure_readable_by, ensure_writable_by, NODE_KEY_COLUMNS_FORMAT};
use namidb_storage::read::{
    key_column_loads, set_key_column_reads_for_tests, set_projected_node_reads_for_tests, NodeView,
    Snapshot,
};
use namidb_storage::sst::nodes::property_pages::set_node_key_columns_for_tests;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

const PROPS: [&str; 9] = [
    "id",
    "creationDate",
    "day",
    "at",
    "score",
    "flag",
    "name",
    "content",
    "late",
];

fn nid(i: u64) -> NodeId {
    NodeId::from_uuid(Uuid::from_bytes(
        ((i as u128 + 1) << 64 | 0x77).to_be_bytes(),
    ))
}

/// A record whose value types depend on `phase`: `creationDate` is an
/// integer, then a datetime, then sometimes a string; `late` exists only
/// from phase 2; `content` is sometimes longer than a key column holds.
fn record(rng: &mut Rng, i: u64, phase: u64) -> BTreeMap<String, Value> {
    let mut properties = BTreeMap::new();
    for name in PROPS {
        if rng.below(8) == 0 {
            continue;
        }
        let value = match name {
            _ if rng.below(12) == 0 => Value::Null,
            "id" => Value::I64(i as i64 * 7 - 300),
            "creationDate" => match (phase % 3, rng.below(4)) {
                (0, _) => Value::I64(1_300_000_000_000 + rng.below(1 << 30) as i64),
                (1, _) => Value::DateTime(rng.next() as i64 >> 8),
                (_, 0) => Value::Str(format!("d{}", rng.below(100))),
                _ => Value::I64(rng.below(1 << 20) as i64),
            },
            "day" => Value::Date(rng.below(40_000) as i32 - 20_000),
            "at" => Value::DateTime(rng.next() as i64),
            "score" => match rng.below(20) {
                0 => Value::F64(f64::NAN),
                1 => Value::F64(-0.0),
                _ => Value::F64(rng.below(10_000) as f64 / 3.0),
            },
            "flag" => Value::Bool(rng.below(2) == 0),
            "name" => Value::Str(format!("n{}é", rng.below(1000))),
            "content" => {
                if rng.below(3) == 0 {
                    Value::Str("long ".repeat(20))
                } else {
                    Value::Str(format!("c{i}"))
                }
            }
            _ => {
                if phase < 2 {
                    continue;
                }
                Value::I64(phase as i64 * 1000 + i as i64)
            }
        };
        properties.insert(name.to_string(), value);
    }
    properties
}

type Model = HashMap<u64, Option<BTreeMap<String, Value>>>;

fn fmt(map: &BTreeMap<String, Value>) -> String {
    // NaN != NaN: compare through Debug, which prints both the same.
    format!("{map:?}")
}

fn same_views(a: &[Option<NodeView>], b: &[Option<NodeView>]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| match (x, y) {
            (None, None) => true,
            (Some(x), Some(y)) => {
                x.id == y.id
                    && x.labels == y.labels
                    && x.lsn == y.lsn
                    && fmt(&x.properties.to_btree_map()) == fmt(&y.properties.to_btree_map())
            }
            _ => false,
        })
}

async fn check(snap: &Snapshot<'_>, model: &Model, rng: &mut Rng, nodes: u64, rounds: usize) {
    // Every node against the model, through the whole-record read.
    let all: Vec<NodeId> = (0..nodes + 5).map(nid).collect();
    let whole = snap.batch_lookup_nodes("", &all).await.unwrap();
    for (i, view) in whole.iter().enumerate() {
        // A NaN property is stored as null (the record encoding has no NaN).
        let want = model.get(&(i as u64)).cloned().flatten().map(|mut map| {
            for value in map.values_mut() {
                if matches!(value, Value::F64(f) if f.is_nan()) {
                    *value = Value::Null;
                }
            }
            map
        });
        match (view, want) {
            (None, None) => {}
            (Some(view), Some(want)) => assert_eq!(
                fmt(&view.properties.to_btree_map()),
                fmt(&want),
                "node {i}: whole read differs from the model"
            ),
            (got, want) => panic!("node {i}: whole read {got:?}, model {want:?}"),
        }
    }
    // Projected reads (key columns on, then off) against the whole read.
    for _ in 0..rounds {
        let n = 1 + rng.below(nodes + 10) as usize;
        let ids: Vec<NodeId> = (0..n).map(|_| nid(rng.below(nodes + 5))).collect();
        let mut keep = BTreeSet::new();
        for name in PROPS.iter().chain(["missing"].iter()) {
            if rng.below(2) == 0 {
                keep.insert(name.to_string());
            }
        }
        let mut whole = snap.batch_lookup_nodes("", &ids).await.unwrap();
        for view in whole.iter_mut().flatten() {
            view.properties
                .make_mut()
                .retain(|name, _| keep.contains(name));
        }
        for reads in [true, false] {
            set_key_column_reads_for_tests(Some(reads));
            let projected = snap
                .batch_lookup_nodes_projected(&ids, &keep)
                .await
                .unwrap();
            assert!(
                same_views(&whole, &projected),
                "projected read (key columns {reads}) differs for {keep:?}"
            );
        }
        set_key_column_reads_for_tests(Some(true));
    }
}

fn manifest_of(session: &WriterSession) -> namidb_storage::manifest::Manifest {
    (*session.snapshot().manifest().manifest).clone()
}

/// The stamp requires format 4 exactly when a key-column SST is referenced.
fn check_stamp(session: &WriterSession) {
    let manifest = manifest_of(session);
    let key_columns = namidb_storage::format::has_node_key_columns(&manifest);
    let stamp = manifest.storage_format.clone().expect("stamped");
    if key_columns {
        assert_eq!(stamp.min_reader_version, NODE_KEY_COLUMNS_FORMAT);
        assert_eq!(stamp.min_writer_version, NODE_KEY_COLUMNS_FORMAT);
        // A 3.6 build (newest format 3) refuses to read or write it.
        assert!(ensure_readable_by(&manifest, 3).is_err());
        assert!(ensure_writable_by(&manifest, 3).is_err());
    } else {
        assert!(
            stamp.min_reader_version < NODE_KEY_COLUMNS_FORMAT,
            "{stamp:?}"
        );
        ensure_writable_by(&manifest, 3).unwrap();
    }
}

async fn rewrite_all(session: &mut WriterSession) -> usize {
    let todo = session
        .compaction_basis()
        .rewrite_node_ssts()
        .await
        .unwrap();
    for sst in &todo {
        let basis = session.compaction_basis();
        let (prepared, _) = basis.prepare_node_layout_migration(sst.id).await.unwrap();
        session.install_prepared_compaction(prepared).await.unwrap();
    }
    assert!(session
        .compaction_basis()
        .rewrite_node_ssts()
        .await
        .unwrap()
        .is_empty());
    todo.len()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn key_columns_mixed_with_format1_pages_answer_like_the_model() {
    set_projected_node_reads_for_tests(Some(true));
    let loads_before = key_column_loads();
    for seed in 1..=10u64 {
        let mut rng = Rng(0xa076_1d64_78bd_642f ^ seed.wrapping_mul(0x9e37_79b9));
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new("tenants", NamespaceId::new(format!("kc-{seed}")).unwrap());
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let nodes = 50 + rng.below(600);
        let mut model: Model = HashMap::new();
        let phases = 3 + rng.below(4);
        for phase in 0..phases {
            // Mixed store: each phase writes with key columns on or off.
            let key_columns = (seed + phase) % 3 != 0;
            set_node_key_columns_for_tests(Some(key_columns));
            for i in 0..nodes {
                let action = if phase == 0 { 0 } else { rng.below(10) };
                match action {
                    0..=3 => {
                        let properties = record(&mut rng, i, phase);
                        let rec = NodeWriteRecord {
                            properties: properties.clone(),
                            schema_version: 0,
                            ..Default::default()
                        };
                        session.upsert_node("Message", nid(i), &rec).unwrap();
                        model.insert(i, Some(properties));
                    }
                    4 => {
                        session.tombstone_node("Message", nid(i)).unwrap();
                        model.insert(i, None);
                    }
                    _ => {}
                }
            }
            session.commit_batch().await.unwrap();
            session.flush(Schema::empty()).await.unwrap();
            check_stamp(&session);
            match rng.below(4) {
                0 => {
                    session.compact_l0(&Schema::empty()).await.unwrap();
                    check_stamp(&session);
                }
                1 => {
                    // Restart: a fresh session over the same store.
                    drop(session);
                    session = WriterSession::open(store.clone(), paths.clone())
                        .await
                        .unwrap();
                }
                _ => {}
            }
            let snap = session.snapshot();
            check(&snap, &model, &mut rng, nodes, 6).await;
        }
        // Unflushed writes shadow every SST, key columns included.
        for i in 0..nodes {
            if rng.below(6) == 0 {
                let properties = record(&mut rng, i, phases);
                let rec = NodeWriteRecord {
                    properties: properties.clone(),
                    schema_version: 0,
                    ..Default::default()
                };
                session.upsert_node("Message", nid(i), &rec).unwrap();
                model.insert(i, Some(properties));
            } else if rng.below(10) == 0 {
                session.tombstone_node("Message", nid(i)).unwrap();
                model.insert(i, None);
            }
        }
        session.commit_batch().await.unwrap();
        {
            let snap = session.snapshot();
            check(&snap, &model, &mut rng, nodes, 6).await;
        }
        session.flush(Schema::empty()).await.unwrap();

        // Explicit rewrite into key columns, then back to format 1 (the way
        // back to 3.6), then forward again; reads stay equal throughout.
        set_node_key_columns_for_tests(Some(true));
        rewrite_all(&mut session).await;
        check_stamp(&session);
        assert!(namidb_storage::format::has_node_key_columns(&manifest_of(
            &session
        )));
        check(&session.snapshot(), &model, &mut rng, nodes, 4).await;

        set_node_key_columns_for_tests(Some(false));
        rewrite_all(&mut session).await;
        assert!(!namidb_storage::format::has_node_key_columns(&manifest_of(
            &session
        )));
        check_stamp(&session);
        check(&session.snapshot(), &model, &mut rng, nodes, 4).await;

        set_node_key_columns_for_tests(Some(true));
        rewrite_all(&mut session).await;
        check_stamp(&session);
        drop(session);
        let session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        check_stamp(&session);
        check(&session.snapshot(), &model, &mut rng, nodes, 4).await;
    }
    assert!(
        key_column_loads() > loads_before,
        "no read was answered from a key column"
    );
    set_node_key_columns_for_tests(None);
    set_key_column_reads_for_tests(None);
    set_projected_node_reads_for_tests(None);
}

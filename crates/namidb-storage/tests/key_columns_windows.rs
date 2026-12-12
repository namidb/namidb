//! Node key columns (`.npp` format 2) over SSTs larger than one key-column
//! block (65,536 rows): properties present in only some windows, a window
//! with no cell of a property, values at the edges of every kind, nodes
//! with no properties, and properties that change kind between SSTs. Written
//! from the layout description in `docs/architecture/storage-format.md`.
//!
//! Every projected read (key columns on and off) is compared with a model of
//! the acknowledged writes, across: an SST with key columns, a newer SST
//! without them (a mixed store), unflushed updates and deletions shadowing
//! both, a compaction, an explicit rewrite out of and back into key columns,
//! and a restart.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::{NamespaceId, NodeId, Schema, Value};
use namidb_storage::read::{
    key_column_loads, set_key_column_reads_for_tests, set_projected_node_reads_for_tests, Snapshot,
};
use namidb_storage::sst::nodes::property_pages::set_node_key_columns_for_tests;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};

const BLOCK: u64 = 65_536;
const NODES: u64 = 2 * BLOCK + 9_000;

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

fn nid(i: u64) -> NodeId {
    NodeId::from_uuid(Uuid::from_bytes(
        ((i as u128 + 1) << 64 | 0x5a).to_be_bytes(),
    ))
}

const PROPS: [&str; 14] = [
    "big", "f", "d", "dt", "b", "s64", "empty", "w1", "sparse", "tail", "chg", "nul", "long",
    "absent",
];

/// Edge values of every kind a key column holds; `phase` changes the kind
/// of `chg` (an integer in even phases, a string in odd ones).
fn record(rng: &mut Rng, i: u64, phase: u64) -> BTreeMap<String, Value> {
    let mut map = BTreeMap::new();
    if i.is_multiple_of(97) {
        return map; // a labelled node with no properties
    }
    let pick = |rng: &mut Rng, n: u64| rng.below(n);
    map.insert(
        "big".into(),
        Value::I64(match pick(rng, 4) {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => -(i as i64),
            _ => (rng.next() as i64) ^ phase as i64,
        }),
    );
    if pick(rng, 3) != 0 {
        map.insert(
            "f".into(),
            Value::F64(match pick(rng, 6) {
                0 => f64::INFINITY,
                1 => f64::NEG_INFINITY,
                2 => -0.0,
                3 => f64::MIN_POSITIVE / 4.0,
                _ => (rng.next() >> 11) as f64 / 3.0 - 1e12,
            }),
        );
    }
    if pick(rng, 2) == 0 {
        map.insert(
            "d".into(),
            Value::Date(match pick(rng, 4) {
                0 => i32::MIN,
                1 => i32::MAX,
                _ => rng.next() as i32,
            }),
        );
    }
    if pick(rng, 2) == 0 {
        map.insert(
            "dt".into(),
            Value::DateTime(match pick(rng, 4) {
                0 => i64::MIN,
                1 => i64::MAX,
                _ => rng.next() as i64,
            }),
        );
    }
    if pick(rng, 2) == 0 {
        map.insert("b".into(), Value::Bool(pick(rng, 2) == 0));
    }
    if pick(rng, 2) == 0 {
        // 64 bytes exactly, with two-byte characters, or shorter.
        let text = match pick(rng, 3) {
            0 => "ñ".repeat(32),
            1 => format!("{:0>64}", i),
            _ => format!("v{}-{}", i, phase),
        };
        map.insert("s64".into(), Value::Str(text));
    }
    if pick(rng, 4) == 0 {
        map.insert("empty".into(), Value::Str(String::new()));
    }
    // Only inside the second block of the first SST.
    if (BLOCK..2 * BLOCK).contains(&i) && pick(rng, 3) == 0 {
        map.insert("w1".into(), Value::I64(i as i64 * 3));
    }
    if i % 1_000 == 7 {
        map.insert("sparse".into(), Value::Str(format!("s{i}")));
    }
    if i + 40 >= NODES {
        map.insert("tail".into(), Value::DateTime(i as i64));
    }
    map.insert(
        "chg".into(),
        if phase.is_multiple_of(2) {
            Value::I64(i as i64)
        } else {
            Value::Str(format!("c{i}"))
        },
    );
    if pick(rng, 5) == 0 {
        map.insert("nul".into(), Value::Null);
    }
    if pick(rng, 50) == 0 {
        // Too long for a key column: the pages answer it.
        map.insert("long".into(), Value::Str("L".repeat(65)));
    } else if pick(rng, 3) == 0 {
        map.insert("long".into(), Value::Str("l".into()));
    }
    map
}

type Model = HashMap<u64, Option<BTreeMap<String, Value>>>;

fn render(map: &BTreeMap<String, Value>) -> String {
    format!("{map:?}")
}

fn want(model: &Model, i: u64, keep: &BTreeSet<String>) -> Option<String> {
    model.get(&i).cloned().flatten().map(|mut map| {
        map.retain(|name, _| keep.contains(name));
        render(&map)
    })
}

/// Projected reads of `ids` with key columns on and off, against the model.
async fn check_ids(snap: &Snapshot<'_>, model: &Model, ids: &[u64], keep: &BTreeSet<String>) {
    let node_ids: Vec<NodeId> = ids.iter().map(|i| nid(*i)).collect();
    for reads in [true, false] {
        set_key_column_reads_for_tests(Some(reads));
        let got = snap
            .batch_lookup_nodes_projected(&node_ids, keep)
            .await
            .unwrap();
        assert_eq!(got.len(), ids.len());
        for (i, view) in ids.iter().zip(&got) {
            let got = view.as_ref().map(|view| {
                assert_eq!(view.id, nid(*i));
                render(&view.properties.to_btree_map())
            });
            assert_eq!(
                got,
                want(model, *i, keep),
                "node {i}, key-column reads {reads}, keep {keep:?}"
            );
        }
    }
    set_key_column_reads_for_tests(Some(true));
}

async fn check(snap: &Snapshot<'_>, model: &Model, rng: &mut Rng, what: &str) {
    let all: BTreeSet<String> = PROPS.iter().map(|p| p.to_string()).collect();
    // The rows around each block boundary and the last rows.
    let mut edges = Vec::new();
    for start in [0, BLOCK - 70, 2 * BLOCK - 70, NODES - 70] {
        edges.extend(start..(start + 140).min(NODES + 3));
    }
    check_ids(snap, model, &edges, &all).await;
    // The whole-record read agrees with the model too.
    let node_ids: Vec<NodeId> = edges.iter().map(|i| nid(*i)).collect();
    let whole = snap.batch_lookup_nodes("", &node_ids).await.unwrap();
    for (i, view) in edges.iter().zip(&whole) {
        assert_eq!(
            view.as_ref()
                .map(|view| render(&view.properties.to_btree_map())),
            want(model, *i, &all),
            "node {i}: whole read"
        );
    }
    for round in 0..8 {
        let mut keep = BTreeSet::new();
        for name in PROPS {
            if rng.below(3) == 0 {
                keep.insert(name.to_string());
            }
        }
        if keep.is_empty() {
            keep.insert("w1".to_string());
        }
        // A random sample spread over every window, ascending or not.
        let n = 1 + rng.below(3_000) as usize;
        let mut ids: Vec<u64> = (0..n).map(|_| rng.below(NODES + 3)).collect();
        if round % 2 == 0 {
            ids.sort_unstable();
            ids.dedup();
        }
        check_ids(snap, model, &ids, &keep).await;
    }
    // A whole window, all properties.
    let window: Vec<u64> = (BLOCK..2 * BLOCK).step_by(3).collect();
    check_ids(snap, model, &window, &all).await;
    eprintln!("{what}: ok");
}

fn upsert(session: &mut WriterSession, model: &mut Model, i: u64, map: BTreeMap<String, Value>) {
    let rec = NodeWriteRecord {
        properties: map.clone(),
        schema_version: 0,
        ..Default::default()
    };
    session.upsert_node("Item", nid(i), &rec).unwrap();
    // Ad-hoc properties store a non-finite float as null (3.x record
    // encoding, unrelated to key columns).
    let mut map = map;
    for value in map.values_mut() {
        if matches!(value, Value::F64(f) if !f.is_finite()) {
            *value = Value::Null;
        }
    }
    model.insert(i, Some(map));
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
    todo.len()
}

fn stamp_reader(session: &WriterSession) -> u32 {
    session
        .snapshot()
        .manifest()
        .manifest
        .storage_format
        .as_ref()
        .map(|stamp| stamp.min_reader_version)
        .unwrap_or(0)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn key_columns_across_blocks_mixed_layouts_and_shadowing_match_the_model() {
    set_projected_node_reads_for_tests(Some(true));
    let mut rng = Rng(0x0dd5_eed5_1234_5678);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("t", NamespaceId::new("kc-windows").unwrap());
    let mut session = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();
    let mut model: Model = HashMap::new();

    // Phase 0: one SST of every node, with key columns.
    set_node_key_columns_for_tests(Some(true));
    for chunk in (0..NODES).collect::<Vec<_>>().chunks(10_000) {
        for &i in chunk {
            let map = record(&mut rng, i, 0);
            upsert(&mut session, &mut model, i, map);
        }
        session.commit_batch().await.unwrap();
    }
    session.flush(Schema::empty()).await.unwrap();
    assert_eq!(stamp_reader(&session), 4);
    let loads = key_column_loads();
    check(&session.snapshot(), &model, &mut rng, "one key-column SST").await;
    assert!(
        key_column_loads() > loads,
        "no projected read was answered from a key column"
    );

    // Phase 1: a newer SST without key columns (updates that drop or retype
    // properties, deletions): a mixed store.
    set_node_key_columns_for_tests(Some(false));
    for i in 0..NODES {
        match rng.below(10) {
            0 => {
                let map = record(&mut rng, i, 1);
                upsert(&mut session, &mut model, i, map);
            }
            1 => {
                session.tombstone_node("Item", nid(i)).unwrap();
                model.insert(i, None);
            }
            _ => {}
        }
        if i % 10_000 == 9_999 {
            session.commit_batch().await.unwrap();
        }
    }
    session.commit_batch().await.unwrap();
    session.flush(Schema::empty()).await.unwrap();
    check(&session.snapshot(), &model, &mut rng, "mixed store").await;

    // Phase 2: unflushed updates and deletions over both SSTs, including
    // removing a property a key column holds and re-creating a deleted node.
    set_node_key_columns_for_tests(Some(true));
    for i in 0..NODES {
        match rng.below(12) {
            0 => {
                let mut map = model.get(&i).cloned().flatten().unwrap_or_default();
                map.remove("big");
                map.remove("w1");
                map.insert("s64".into(), Value::Str(format!("new{i}")));
                upsert(&mut session, &mut model, i, map);
            }
            1 => {
                session.tombstone_node("Item", nid(i)).unwrap();
                model.insert(i, None);
            }
            2 => {
                let map = record(&mut rng, i, 2);
                upsert(&mut session, &mut model, i, map);
            }
            _ => {}
        }
        if i % 10_000 == 9_999 {
            session.commit_batch().await.unwrap();
        }
    }
    session.commit_batch().await.unwrap();
    check(
        &session.snapshot(),
        &model,
        &mut rng,
        "memtable over both SSTs",
    )
    .await;

    // Flush (key columns on), then compact everything into one SST.
    session.flush(Schema::empty()).await.unwrap();
    check(&session.snapshot(), &model, &mut rng, "three SSTs").await;
    session.compact_l0(&Schema::empty()).await.unwrap();
    check(&session.snapshot(), &model, &mut rng, "compacted").await;
    assert_eq!(stamp_reader(&session), 4);

    // Rewrite out of key columns (the way back to 3.6), then into them.
    set_node_key_columns_for_tests(Some(false));
    assert!(rewrite_all(&mut session).await > 0);
    assert!(stamp_reader(&session) < 4, "stamp not lowered");
    check(&session.snapshot(), &model, &mut rng, "rewritten without").await;
    set_node_key_columns_for_tests(Some(true));
    assert!(rewrite_all(&mut session).await > 0);
    assert_eq!(stamp_reader(&session), 4);
    drop(session);
    let session = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();
    assert_eq!(stamp_reader(&session), 4);
    check(
        &session.snapshot(),
        &model,
        &mut rng,
        "rewritten with, reopened",
    )
    .await;

    set_node_key_columns_for_tests(None);
    set_key_column_reads_for_tests(None);
    set_projected_node_reads_for_tests(None);
}

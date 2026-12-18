//! `Snapshot::batch_lookup_nodes_projected` against `batch_lookup_nodes`
//! (3.7): on random graphs spread over several SSTs (updates, relabels and
//! tombstones across flushes, a compaction, unflushed writes in the
//! memtable), the projected read must return exactly the whole read's views
//! with their properties restricted to the requested set, for any id batch
//! (absent ids and duplicates included) and any property set.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::{NamespaceId, NodeId, Schema, Value};
use namidb_storage::read::{
    projected_background_index_builds, projected_read_cache_bytes, projected_read_counts,
    projected_read_filtered, set_projected_node_reads_for_tests, NodeView, ProjectedNodeFilter,
    Snapshot,
};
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

const PROPS: [&str; 6] = ["id", "creationDate", "content", "score", "tags", "flag"];
const LABELS: [&str; 4] = ["Message", "Post", "Comment", "Person"];

fn nid(i: u64) -> NodeId {
    // Spread ids over the key space, ascending in `i`.
    NodeId::from_uuid(Uuid::from_bytes(
        ((i as u128 + 1) << 64 | 0x5a5a).to_be_bytes(),
    ))
}

fn random_record(rng: &mut Rng, i: u64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    for name in PROPS {
        let value = match (name, rng.below(10)) {
            (_, 0) => continue,
            (_, 1) => Value::Null,
            ("id", _) => Value::I64(i as i64 * 3 + 7),
            ("creationDate", _) => Value::I64(1_000_000 + rng.below(1_000) as i64),
            ("content", _) => Value::Str(format!("text {} {}", i, rng.below(1_000_000))),
            ("score", _) => Value::F64(rng.below(1000) as f64 / 7.0),
            ("tags", _) => Value::List(vec![
                Value::Str(format!("t{}", rng.below(5))),
                Value::I64(rng.below(9) as i64),
            ]),
            _ => Value::Bool(rng.below(2) == 0),
        };
        properties.insert(name.to_string(), value);
    }
    NodeWriteRecord {
        properties,
        schema_version: 0,
        ..Default::default()
    }
}

fn random_labels(rng: &mut Rng) -> Vec<String> {
    let mut out = Vec::new();
    for label in LABELS {
        if rng.below(3) == 0 {
            out.push(label.to_string());
        }
    }
    if out.is_empty() {
        out.push(LABELS[rng.below(LABELS.len() as u64) as usize].to_string());
    }
    out
}

fn project(views: Vec<Option<NodeView>>, keep: &BTreeSet<String>) -> Vec<Option<NodeView>> {
    views
        .into_iter()
        .map(|view| {
            view.map(|mut view| {
                view.properties
                    .make_mut()
                    .retain(|name, _| keep.contains(name));
                view
            })
        })
        .collect()
}

fn same(a: &[Option<NodeView>], b: &[Option<NodeView>]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| match (x, y) {
            (None, None) => true,
            (Some(x), Some(y)) => {
                x.id == y.id
                    && x.labels == y.labels
                    && x.lsn == y.lsn
                    && x.schema_version == y.schema_version
                    && format!("{:?}", x.properties) == format!("{:?}", y.properties)
            }
            _ => false,
        })
}

/// `creationDate < below` (a missing or null date fails), the shape of a
/// date-range filter pushed into the read.
struct DateBelow {
    properties: Vec<String>,
    below: i64,
}

impl ProjectedNodeFilter for DateBelow {
    fn properties(&self) -> &[String] {
        &self.properties
    }

    fn accepts(&self, values: &[Option<Value>]) -> bool {
        matches!(values[0], Some(Value::I64(date)) if date < self.below)
    }
}

fn date_passes(view: &NodeView, below: i64) -> bool {
    matches!(view.properties.get("creationDate"), Some(Value::I64(date)) if *date < below)
}

/// The filtered read returns the unfiltered read's view for every node the
/// filter passes, and `None` or that same view (a memtable winner is not
/// filtered) for every other one.
async fn compare_filtered(
    snap: &Snapshot<'_>,
    ids: &[NodeId],
    keep: &BTreeSet<String>,
    rng: &mut Rng,
) {
    let mut keep = keep.clone();
    keep.insert("creationDate".to_string());
    let filter = DateBelow {
        properties: vec!["creationDate".to_string()],
        below: 1_000_000 + rng.below(1_000) as i64,
    };
    let whole = project(snap.batch_lookup_nodes("", ids).await.unwrap(), &keep);
    let Some(filtered) = snap
        .try_batch_lookup_nodes_projected_filtered(ids, &keep, Some(&filter))
        .await
        .unwrap()
    else {
        return;
    };
    assert_eq!(whole.len(), filtered.len());
    for (whole, filtered) in whole.iter().zip(&filtered) {
        match (whole, filtered) {
            (Some(view), Some(_)) => assert!(
                same(std::slice::from_ref(whole), std::slice::from_ref(filtered)),
                "a filtered view differs: {view:?} / {filtered:?}"
            ),
            (Some(view), None) => assert!(
                !date_passes(view, filter.below),
                "a node the filter passes was dropped: {view:?}"
            ),
            (None, None) => {}
            (None, Some(view)) => panic!("an absent node was returned: {view:?}"),
        }
    }
}

async fn compare(snap: &Snapshot<'_>, rng: &mut Rng, nodes: u64, rounds: usize) {
    for _ in 0..rounds {
        let n = 1 + rng.below(nodes + 10) as usize;
        let ids: Vec<NodeId> = (0..n).map(|_| nid(rng.below(nodes + 20))).collect();
        let mut keep = BTreeSet::new();
        for name in PROPS.iter().chain(["missing"].iter()) {
            if rng.below(2) == 0 {
                keep.insert(name.to_string());
            }
        }
        let whole = project(snap.batch_lookup_nodes("", &ids).await.unwrap(), &keep);
        let projected = snap
            .batch_lookup_nodes_projected(&ids, &keep)
            .await
            .unwrap();
        assert!(
            same(&whole, &projected),
            "projected read differs for keep {keep:?}:\nwhole {whole:?}\nprojected {projected:?}"
        );
        compare_filtered(snap, &ids, &keep, rng).await;
    }
}

#[tokio::test]
async fn projected_reads_match_whole_reads_on_random_graphs() {
    set_projected_node_reads_for_tests(Some(true));
    let (served_before, fallbacks_before) = projected_read_counts();
    let filtered_before = projected_read_filtered();
    for seed in 1..=12u64 {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ seed.wrapping_mul(0x2545_f491_4f6c_dd1d));
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new("tenants", NamespaceId::new(format!("pr-{seed}")).unwrap());
        let mut session = WriterSession::open(store, paths).await.unwrap();
        let nodes = 40 + rng.below(400);
        let flushes = 1 + rng.below(4);
        for round in 0..flushes {
            for i in 0..nodes {
                // The first round writes every node; later rounds rewrite,
                // relabel or delete some of them.
                let action = if round == 0 { 0 } else { rng.below(10) };
                match action {
                    0..=2 => {
                        let labels = random_labels(&mut rng);
                        let record = random_record(&mut rng, i);
                        session
                            .upsert_node_with_labels(labels, nid(i), &record)
                            .unwrap();
                    }
                    3 => {
                        session.tombstone_node("Message", nid(i)).unwrap();
                    }
                    _ => {}
                }
            }
            session.commit_batch().await.unwrap();
            session.flush(Schema::empty()).await.unwrap();
        }
        if seed.is_multiple_of(3) {
            session.compact_l0(&Schema::empty()).await.unwrap();
        }
        {
            let snap = session.snapshot();
            compare(&snap, &mut rng, nodes, 12).await;
        }
        // Unflushed writes: the memtable wins over the SSTs.
        for i in 0..nodes {
            match rng.below(12) {
                0 => {
                    let record = random_record(&mut rng, i);
                    session
                        .upsert_node_with_labels(random_labels(&mut rng), nid(i), &record)
                        .unwrap();
                }
                1 => {
                    session.tombstone_node("Message", nid(i)).unwrap();
                }
                _ => {}
            }
        }
        session.commit_batch().await.unwrap();
        let snap = session.snapshot();
        compare(&snap, &mut rng, nodes, 12).await;
        // The switch off gives the same answer through the whole read.
        set_projected_node_reads_for_tests(Some(false));
        compare(&snap, &mut rng, nodes, 3).await;
        set_projected_node_reads_for_tests(Some(true));
    }
    let (served_after, fallbacks_after) = projected_read_counts();
    assert!(
        served_after > served_before,
        "the projected route was never taken"
    );
    assert!(
        projected_read_filtered() > filtered_before,
        "the filter never dropped a node on the pages"
    );
    // Every SST written here has property pages: nothing falls back.
    assert_eq!(fallbacks_after, fallbacks_before);
    // The memory guard's reclaim releases the projected-read cache with the
    // other shared caches (its budget is outside NAMIDB_CACHE_MAX_BYTES).
    assert!(projected_read_cache_bytes() > 0, "nothing was cached");
    namidb_storage::clear_shared_caches();
    assert_eq!(projected_read_cache_bytes(), 0);
    set_projected_node_reads_for_tests(None);
}

/// 3.7 cold path: reads that are each too small to justify a structural
/// index never build one inline. The read whose demand completes the
/// threshold reads whole records and starts the build in the background;
/// the reads after it are answered by the index.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn small_reads_build_the_structural_index_in_the_background() {
    set_projected_node_reads_for_tests(Some(true));
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("pr-background").unwrap());
    let mut session = WriterSession::open(store, paths).await.unwrap();
    let mut rng = Rng(77);
    let nodes = 1600u64;
    for i in 0..nodes {
        let record = random_record(&mut rng, i);
        session
            .upsert_node_with_labels(vec!["Message".to_string()], nid(i), &record)
            .unwrap();
    }
    session.commit_batch().await.unwrap();
    session.flush(Schema::empty()).await.unwrap();
    let snap = session.snapshot();
    let keep: BTreeSet<String> = ["id".to_string()].into();
    let builds_before = projected_background_index_builds();
    // 50 ids a read: 800 < 1600 rows, so no read alone justifies the index;
    // the second one completes the demand of a sixteenth.
    let batch = |start: u64| (start..start + 50).map(nid).collect::<Vec<_>>();
    for start in [0, 50] {
        assert!(
            snap.try_batch_lookup_nodes_projected(&batch(start), &keep)
                .await
                .unwrap()
                .is_none(),
            "a small read must not build the index inline"
        );
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while projected_background_index_builds() == builds_before {
        assert!(
            std::time::Instant::now() < deadline,
            "the background build never finished"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let ids = batch(200);
    let projected = snap
        .try_batch_lookup_nodes_projected(&ids, &keep)
        .await
        .unwrap()
        .expect("answered by the index built in the background");
    let whole = project(snap.batch_lookup_nodes("", &ids).await.unwrap(), &keep);
    assert!(same(&whole, &projected));
    set_projected_node_reads_for_tests(None);
}

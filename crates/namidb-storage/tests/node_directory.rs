//! The node directory (3.7, `NAMIDB_NODE_DIRECTORY`): projected reads that
//! find rows through each structural index's id table, reconcile versions
//! by input position and let a filter decide on typed cells. Checked on
//! randomized stores that mix node SSTs with and without key columns,
//! several SSTs holding the same node (updates after a flush), tombstones,
//! label changes, unflushed updates and deletes newer than every stored
//! version, compactions and restarts: the directory's answers equal the
//! whole-record read, and the filtered read equals the same read with the
//! directory off.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::{NamespaceId, NodeId, Schema, Value};
use namidb_storage::read::{
    projected_read_counts, projected_read_typed_decisions, set_node_directory_for_tests,
    set_projected_node_reads_for_tests, FilterCell, KeyCell, NodeView, ProjectedNodeFilter,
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

const PROPS: [&str; 6] = ["id", "creationDate", "name", "score", "flag", "content"];
const LABELS: [&str; 4] = ["Message", "Post", "Comment", "Person"];

fn nid(i: u64) -> NodeId {
    // Ids of two shapes: crafted with a constant low half, and spread.
    let raw = if i.is_multiple_of(2) {
        (i as u128 + 1) << 64 | 0x5a5a
    } else {
        (i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835) | 1
    };
    NodeId::from_uuid(Uuid::from_bytes(raw.to_be_bytes()))
}

fn record(rng: &mut Rng, i: u64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    for name in PROPS {
        if rng.below(6) == 0 {
            continue;
        }
        let value = match name {
            _ if rng.below(15) == 0 => Value::Null,
            "id" => Value::I64(i as i64),
            "creationDate" => match rng.below(10) {
                0 => Value::DateTime(rng.below(1 << 20) as i64),
                1 => Value::Str(format!("d{}", rng.below(50))),
                2 => Value::F64(rng.below(2_000_000) as f64),
                _ => Value::I64(rng.below(2_000_000) as i64),
            },
            "name" => Value::Str(format!("n{}", rng.below(300))),
            "score" => Value::F64(rng.below(1000) as f64 / 7.0),
            "flag" => Value::Bool(rng.below(2) == 0),
            _ => Value::Str("x".repeat(1 + rng.below(100) as usize)),
        };
        properties.insert(name.to_string(), value);
    }
    NodeWriteRecord {
        properties,
        schema_version: 0,
        ..Default::default()
    }
}

fn labels(rng: &mut Rng) -> Vec<String> {
    let mut out = vec![LABELS[rng.below(4) as usize].to_string()];
    if rng.below(3) == 0 {
        out.push(LABELS[rng.below(4) as usize].to_string());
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

/// `creationDate < below` on integers, `name = equal` on strings; any other
/// kind fails. `typed` decides on typed cells too (as `accepts` would),
/// leaving a float to `accepts`.
struct Probe {
    properties: Vec<String>,
    below: i64,
    equal: Option<String>,
    typed: bool,
}

impl Probe {
    fn pass_date(&self, value: Option<&Value>) -> bool {
        matches!(value, Some(Value::I64(date)) if *date < self.below)
    }

    fn pass_name(&self, value: Option<&Value>) -> bool {
        match &self.equal {
            None => true,
            Some(equal) => matches!(value, Some(Value::Str(name)) if name == equal),
        }
    }
}

impl ProjectedNodeFilter for Probe {
    fn properties(&self) -> &[String] {
        &self.properties
    }

    fn accepts(&self, values: &[Option<Value>]) -> bool {
        self.pass_date(values[0].as_ref())
            && (values.len() < 2 || self.pass_name(values[1].as_ref()))
    }

    fn decide(&self, cells: &[FilterCell<'_>]) -> Option<bool> {
        if !self.typed {
            return None;
        }
        let date = match cells[0] {
            FilterCell::Key(KeyCell::I64(date)) => date < self.below,
            FilterCell::Key(KeyCell::F64(_)) => return None,
            FilterCell::Key(_) => false,
            FilterCell::Value(value) => self.pass_date(value),
        };
        let name = match (cells.get(1), &self.equal) {
            (None, _) | (_, None) => true,
            (Some(FilterCell::Key(KeyCell::Str(name))), Some(equal)) => *name == equal.as_str(),
            (Some(FilterCell::Key(_)), Some(_)) => false,
            (Some(FilterCell::Value(value)), Some(_)) => self.pass_name(*value),
        };
        Some(date && name)
    }
}

async fn check(snap: &Snapshot<'_>, rng: &mut Rng, nodes: u64, rounds: usize) {
    for _ in 0..rounds {
        // Large enough to build the structural indexes inline; duplicates
        // and absent ids included.
        let n = (nodes / 2 + rng.below(nodes + 10)) as usize;
        let ids: Vec<NodeId> = (0..n).map(|_| nid(rng.below(nodes + 30))).collect();
        let mut keep = BTreeSet::new();
        for name in PROPS.iter().chain(["missing"].iter()) {
            if rng.below(2) == 0 {
                keep.insert(name.to_string());
            }
        }
        let whole = project(snap.batch_lookup_nodes("", &ids).await.unwrap(), &keep);
        set_node_directory_for_tests(Some(true));
        let projected = snap
            .batch_lookup_nodes_projected(&ids, &keep)
            .await
            .unwrap();
        assert!(
            same(&whole, &projected),
            "directory read differs for keep {keep:?}:\nwhole {whole:?}\nprojected {projected:?}"
        );

        // Filtered: directory on (typed and untyped) against off.
        let mut keep = keep.clone();
        keep.insert("creationDate".to_string());
        let mut properties = vec!["creationDate".to_string()];
        let equal = (rng.below(2) == 0).then(|| {
            keep.insert("name".to_string());
            properties.push("name".to_string());
            format!("n{}", rng.below(300))
        });
        let below = rng.below(2_000_000) as i64;
        let probe = |typed| Probe {
            properties: properties.clone(),
            below,
            equal: equal.clone(),
            typed,
        };
        let mut answers = Vec::new();
        for (directory, typed) in [(true, true), (true, false), (false, false)] {
            set_node_directory_for_tests(Some(directory));
            let filter = probe(typed);
            answers.push(
                snap.try_batch_lookup_nodes_projected_filtered(&ids, &keep, Some(&filter))
                    .await
                    .unwrap(),
            );
        }
        set_node_directory_for_tests(Some(true));
        let whole = project(snap.batch_lookup_nodes("", &ids).await.unwrap(), &keep);
        if let Some(first) = &answers[0] {
            for other in answers[1..].iter().flatten() {
                assert!(same(first, other), "filtered reads differ");
            }
            let filter = probe(false);
            for (whole, got) in whole.iter().zip(first) {
                match (whole, got) {
                    (Some(_), Some(_)) => {
                        assert!(same(std::slice::from_ref(whole), std::slice::from_ref(got)))
                    }
                    (Some(view), None) => {
                        let values: Vec<Option<Value>> = filter
                            .properties
                            .iter()
                            .map(|name| view.properties.get(name).cloned())
                            .collect();
                        assert!(!filter.accepts(&values), "a passing node was dropped");
                    }
                    (None, None) => {}
                    (None, Some(view)) => panic!("an absent node was returned: {view:?}"),
                }
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn directory_reads_equal_whole_reads_on_mixed_stores() {
    set_projected_node_reads_for_tests(Some(true));
    let (served_before, _) = projected_read_counts();
    let typed_before = projected_read_typed_decisions();
    for seed in 1..=8u64 {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new("tenants", NamespaceId::new(format!("nd-{seed}")).unwrap());
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let nodes = 200 + rng.below(1500);
        for phase in 0..(2 + rng.below(4)) {
            // Each phase writes with key columns on or off: a mixed store.
            set_node_key_columns_for_tests(Some((seed + phase) % 3 != 0));
            for i in 0..nodes {
                let action = if phase == 0 { 0 } else { rng.below(10) };
                match action {
                    0..=2 => {
                        let record = record(&mut rng, i);
                        session
                            .upsert_node_with_labels(labels(&mut rng), nid(i), &record)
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
            match rng.below(4) {
                0 => {
                    session.compact_l0(&Schema::empty()).await.unwrap();
                }
                1 => {
                    drop(session);
                    session = WriterSession::open(store.clone(), paths.clone())
                        .await
                        .unwrap();
                }
                _ => {}
            }
            check(&session.snapshot(), &mut rng, nodes, 4).await;
        }
        // Unflushed updates and deletes, newer than every stored version.
        for i in 0..nodes {
            match rng.below(8) {
                0 => {
                    let record = record(&mut rng, i);
                    session
                        .upsert_node_with_labels(labels(&mut rng), nid(i), &record)
                        .unwrap();
                }
                1 => {
                    session.tombstone_node("Message", nid(i)).unwrap();
                }
                _ => {}
            }
        }
        session.commit_batch().await.unwrap();
        check(&session.snapshot(), &mut rng, nodes, 4).await;
    }
    let (served_after, _) = projected_read_counts();
    assert!(served_after > served_before, "the directory was never used");
    assert!(
        projected_read_typed_decisions() > typed_before,
        "no row was decided on typed cells"
    );
    set_node_key_columns_for_tests(None);
    set_node_directory_for_tests(None);
    set_projected_node_reads_for_tests(None);
}

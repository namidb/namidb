//! A projected read with a node filter refuses the rows of a key-column
//! block whose minimum and maximum the filter refuses as a whole
//! (`ProjectedNodeFilter::range_may_pass`), without evaluating the filter
//! on them. Rows of such a block without the property, with a null or with
//! a NaN are still decided by the filter, and the read answers exactly what
//! it answers with the ranges off, with key-column reads off, and what the
//! whole-node read answers.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::{NamespaceId, NodeId, Schema, Value};
use namidb_storage::read::{
    projected_read_counts, projected_read_range_refused, set_key_column_ranges_for_tests,
    set_key_column_reads_for_tests, set_projected_node_reads_for_tests, NodeView,
    ProjectedNodeFilter,
};
use namidb_storage::sst::nodes::property_pages::set_node_key_columns_for_tests;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};

const BLOCK: u64 = 65_536;
const NODES: u64 = 2 * BLOCK + 5_000;
const THRESHOLD: f64 = (BLOCK + 1_000) as f64;

fn nid(i: u64) -> NodeId {
    NodeId::from_uuid(Uuid::from_bytes(
        ((i as u128 + 1) << 64 | 0x77).to_be_bytes(),
    ))
}

/// `k >= THRESHOLD`, keeping a node without `k` (or with a null): a filter
/// may keep what it cannot decide. Counts its evaluations.
struct AtLeast {
    properties: Vec<String>,
    accepts: AtomicU64,
}

impl ProjectedNodeFilter for AtLeast {
    fn properties(&self) -> &[String] {
        &self.properties
    }

    fn accepts(&self, values: &[Option<Value>]) -> bool {
        self.accepts.fetch_add(1, Ordering::Relaxed);
        match &values[0] {
            Some(Value::F64(k)) => *k >= THRESHOLD,
            Some(Value::Null) | None => true,
            Some(_) => false,
        }
    }

    fn range_may_pass(&self, _slot: usize, _min: &Value, max: &Value) -> bool {
        !matches!(max, Value::F64(max) if *max < THRESHOLD)
    }
}

/// The value of `k` for node `i`: its index, except a negative value, a
/// null or no `k` at all for a few nodes of every block (a NaN is stored as
/// a null, so the null rows stand for it too).
fn k_of(i: u64) -> Option<Value> {
    match i % 1_000 {
        3 => Some(Value::F64(-(i as f64))),
        5 => Some(Value::Null),
        7 => None,
        _ => Some(Value::F64(i as f64)),
    }
}

fn expected(i: u64) -> bool {
    match k_of(i) {
        Some(Value::F64(k)) => k >= THRESHOLD,
        Some(Value::Null) | None => true,
        _ => false,
    }
}

fn summary(views: &[Option<NodeView>]) -> Vec<Option<String>> {
    views
        .iter()
        .map(|view| view.as_ref().map(|view| format!("{:?}", view.properties)))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_block_range_skips_the_filter_and_answers_the_same() {
    set_projected_node_reads_for_tests(Some(true));
    set_node_key_columns_for_tests(Some(true));
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("t", NamespaceId::new("kc-ranges").unwrap());
    let mut session = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();
    for i in 0..NODES {
        let mut properties = BTreeMap::new();
        if let Some(k) = k_of(i) {
            properties.insert("k".to_string(), k);
        }
        properties.insert("name".to_string(), Value::Str(format!("n{i}")));
        let rec = NodeWriteRecord {
            properties,
            schema_version: 0,
            ..Default::default()
        };
        session.upsert_node("Item", nid(i), &rec).unwrap();
        if (i + 1) % 20_000 == 0 {
            session.commit_batch().await.unwrap();
        }
    }
    session.commit_batch().await.unwrap();
    session.flush(Schema::empty()).await.unwrap();

    let ids: Vec<NodeId> = (0..NODES).map(nid).collect();
    let keep: BTreeSet<String> = ["k", "name"].iter().map(|s| s.to_string()).collect();
    let snap = session.snapshot();
    // The whole read, narrowed to the filter's verdict, is the reference.
    let whole = snap.batch_lookup_nodes("", &ids).await.unwrap();
    let reference: Vec<Option<String>> = (0..NODES)
        .zip(summary(&whole))
        .map(|(i, view)| view.filter(|_| expected(i)))
        .collect();

    let mut runs = Vec::new();
    for (reads, ranges) in [(true, true), (true, false), (false, true)] {
        set_key_column_reads_for_tests(Some(reads));
        set_key_column_ranges_for_tests(Some(ranges));
        let filter = AtLeast {
            properties: vec!["k".to_string()],
            accepts: AtomicU64::new(0),
        };
        // The first reads start the SST's structural index in the
        // background (each chunk asks for less than a sixteenth of the
        // rows); ask until the projected route answers.
        let mut got = None;
        for _ in 0..400 {
            got = snap
                .try_batch_lookup_nodes_projected_filtered(&ids, &keep, Some(&filter))
                .await
                .unwrap();
            if got.is_some() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        let got = got.unwrap_or_else(|| {
            panic!(
                "the projected route answers (served, fell back): {:?}",
                projected_read_counts()
            )
        });
        // Count one complete read only.
        filter.accepts.store(0, Ordering::Relaxed);
        let refused_before = projected_read_range_refused();
        let again = snap
            .try_batch_lookup_nodes_projected_filtered(&ids, &keep, Some(&filter))
            .await
            .unwrap()
            .expect("the projected route answers again");
        assert_eq!(summary(&again), summary(&got));
        assert_eq!(
            summary(&got),
            reference,
            "key-column reads {reads}, ranges {ranges}"
        );
        let refused = projected_read_range_refused() - refused_before;
        let evaluated = filter.accepts.load(Ordering::Relaxed);
        runs.push((reads, ranges, refused, evaluated));
    }
    set_key_column_ranges_for_tests(None);
    set_key_column_reads_for_tests(None);
    set_node_key_columns_for_tests(None);
    set_projected_node_reads_for_tests(None);
    eprintln!("runs (reads, ranges, refused by range, filter evaluations): {runs:?}");

    // With ranges on, every number of the first block (all below the
    // threshold) is refused by its block's range alone; the other blocks
    // hold numbers on both sides of it, so none of theirs is...
    let first_block_numeric = (0..BLOCK)
        .filter(|i| matches!(k_of(*i), Some(Value::F64(_))))
        .count() as u64;
    let (_, _, refused_on, evaluated_on) = runs[0];
    assert_eq!(refused_on, first_block_numeric);
    // ...and only the other rows reach the filter.
    let (_, _, refused_off, evaluated_off) = runs[1];
    assert_eq!(refused_off, 0);
    assert_eq!(evaluated_off, NODES);
    assert_eq!(evaluated_on, NODES - refused_on);
    // Pages carry no ranges.
    let (_, _, refused_pages, evaluated_pages) = runs[2];
    assert_eq!(refused_pages, 0);
    assert_eq!(evaluated_pages, NODES);
}

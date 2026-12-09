//! In-memory label membership and small-label projected scans (3.7)
//! against the paged sidecar path and the whole node read.
//!
//! On random graphs spread over several SSTs (relabels, rewrites and
//! tombstones across flushes, a compaction in some seeds, unflushed writes in
//! the memtable), label-membership and existence proofs answered from the
//! in-memory label arrays must equal the proofs read from the sidecar pages,
//! and both must agree with the labels of the whole node read. Projected
//! label scans through the label's postings must return exactly the rows of
//! the structural pass.

use std::collections::BTreeMap;
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::{NamespaceId, NodeId, Schema, Value};
use namidb_storage::label_members::{
    clear_label_members, label_member_stats, label_members_cache_bytes, set_label_members_for_tests,
};
use namidb_storage::read::{
    label_scan_postings_served, set_label_scan_postings_for_tests, NodeView, Snapshot,
};
use namidb_storage::sst::{ScanPredicate, StatScalar};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};

/// Every test of this binary holds this for its whole body: the label-member
/// and label-scan switches, the label-member cache and its counters, and
/// `clear_shared_caches` are process-wide, and each test sets, clears or counts
/// them.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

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

/// `Rare` stays a small share of the rows so the posting scan route runs.
const LABELS: [&str; 5] = ["Message", "Post", "Comment", "Person", "Rare"];

fn nid(i: u64) -> NodeId {
    NodeId::from_uuid(Uuid::from_bytes(
        ((i as u128 + 1) << 64 | 0x7c7c).to_be_bytes(),
    ))
}

fn record(rng: &mut Rng, i: u64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("id".to_string(), Value::I64(i as i64));
    if rng.below(5) != 0 {
        properties.insert("name".to_string(), Value::Str(format!("n{}", rng.below(8))));
    }
    if rng.below(4) != 0 {
        properties.insert("score".to_string(), Value::I64(rng.below(100) as i64));
    }
    NodeWriteRecord {
        properties,
        schema_version: 0,
        ..Default::default()
    }
}

fn labels(rng: &mut Rng) -> Vec<String> {
    let mut out = Vec::new();
    for label in &LABELS[..4] {
        if rng.below(3) == 0 {
            out.push(label.to_string());
        }
    }
    if rng.below(40) == 0 {
        out.push("Rare".to_string());
    }
    if out.is_empty() && rng.below(6) != 0 {
        out.push(LABELS[rng.below(4) as usize].to_string());
    }
    out
}

fn label_sets(rng: &mut Rng) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = LABELS.iter().map(|l| vec![l.to_string()]).collect();
    out.push(vec!["Post".to_string(), "Message".to_string()]);
    out.push(vec!["Person".to_string(), "Rare".to_string()]);
    out.push(vec!["Nowhere".to_string()]);
    let extra = LABELS[rng.below(5) as usize].to_string();
    out.push(vec![extra, "Comment".to_string()]);
    out
}

fn summary(rows: &[NodeView]) -> Vec<String> {
    rows.iter()
        .map(|view| {
            format!(
                "{:?} {:?} {} {} {:?}",
                view.id, view.labels, view.lsn, view.schema_version, view.properties
            )
        })
        .collect()
}

/// Every proof the snapshot can give for random id batches, in one string
/// per call, plus the whole read's answer to check against.
async fn proofs(snap: &Snapshot<'_>, rng: &mut Rng, nodes: u64) -> Vec<String> {
    let mut out = Vec::new();
    for _ in 0..6 {
        let n = 1 + rng.below(nodes + 10) as usize;
        let ids: Vec<NodeId> = (0..n).map(|_| nid(rng.below(nodes + 20))).collect();
        let whole = snap.batch_lookup_nodes("", &ids).await.unwrap();
        for wanted in label_sets(rng) {
            let proof = snap
                .try_batch_nodes_have_labels(&wanted, &ids)
                .await
                .unwrap();
            if let Some(proof) = &proof {
                for ((id, view), member) in ids.iter().zip(&whole).zip(proof) {
                    let truth = view
                        .as_ref()
                        .is_some_and(|view| wanted.iter().all(|l| view.labels.contains(l)));
                    assert_eq!(*member, truth, "{wanted:?} membership of {id:?}");
                }
            }
            out.push(format!("labels {wanted:?} {proof:?}"));
        }
        let exist = snap.try_batch_nodes_exist(&ids).await.unwrap();
        if let Some(exist) = &exist {
            for (view, present) in whole.iter().zip(exist) {
                assert_eq!(*present, view.is_some());
            }
        }
        out.push(format!("exist {exist:?}"));
    }
    out
}

async fn scans(snap: &Snapshot<'_>) -> Vec<String> {
    let mut out = Vec::new();
    let projections: [&[&str]; 3] = [&["name"], &["id", "score"], &[]];
    for label in ["Rare", "Person", "Nowhere"] {
        for projection in projections {
            let projection: Vec<String> = projection.iter().map(|p| p.to_string()).collect();
            let predicate_sets = [
                vec![],
                vec![ScanPredicate::Eq {
                    column: "name".to_string(),
                    value: StatScalar::Utf8("n3".to_string()),
                }],
                vec![ScanPredicate::Gt {
                    column: "score".to_string(),
                    value: StatScalar::Int64(40),
                }],
            ];
            for predicates in predicate_sets {
                let rows = snap
                    .scan_label_with_predicates_and_projection(
                        label,
                        &predicates,
                        Some(&projection),
                    )
                    .await
                    .unwrap();
                out.push(format!(
                    "scan {label} {projection:?} {predicates:?} {:?}",
                    summary(&rows)
                ));
                let after = rows.get(1).map(|row| row.id);
                for (limit, after) in [(1, None), (3, None), (2, after)] {
                    let limited = snap
                        .scan_nodes_with_optional_label_limited(
                            Some(label),
                            &predicates,
                            Some(&projection),
                            limit,
                            after,
                        )
                        .await
                        .unwrap();
                    out.push(format!(
                        "limited {label} {limit} {after:?} {projection:?} {predicates:?} {:?}",
                        summary(&limited)
                    ));
                }
            }
        }
    }
    out
}

async fn everything(snap: &Snapshot<'_>, seed: u64, nodes: u64) -> Vec<String> {
    let mut rng = Rng(seed);
    let mut out = proofs(snap, &mut rng, nodes).await;
    out.extend(scans(snap).await);
    out
}

/// The same answers with every route on, with the label arrays off, and
/// with the posting scan off.
async fn compare_routes(snap: &Snapshot<'_>, seed: u64, nodes: u64) {
    set_label_members_for_tests(Some(true));
    set_label_scan_postings_for_tests(Some(true));
    // Twice: the first call loads the arrays, the second answers from them.
    let first = everything(snap, seed, nodes).await;
    let resident = everything(snap, seed, nodes).await;
    set_label_members_for_tests(Some(false));
    let paged = everything(snap, seed, nodes).await;
    set_label_scan_postings_for_tests(Some(false));
    let structural = everything(snap, seed, nodes).await;
    set_label_members_for_tests(Some(true));
    let memory_no_scan = everything(snap, seed, nodes).await;
    set_label_scan_postings_for_tests(Some(true));
    for (name, other) in [
        ("resident", &resident),
        ("paged", &paged),
        ("structural", &structural),
        ("members without the scan route", &memory_no_scan),
    ] {
        assert_eq!(first.len(), other.len());
        for (a, b) in first.iter().zip(other.iter()) {
            assert_eq!(a, b, "{name} differs");
        }
    }
}

#[tokio::test]
async fn label_routes_match_the_paged_and_whole_reads_on_random_graphs() {
    let _serial = SERIAL.lock().await;
    let hits_before = label_member_stats().hits;
    let served_before = label_scan_postings_served();
    for seed in 1..=10u64 {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new("tenants", NamespaceId::new(format!("lm-{seed}")).unwrap());
        let mut session = WriterSession::open(store, paths).await.unwrap();
        let nodes = 200 + rng.below(600);
        let flushes = 1 + rng.below(3);
        for round in 0..flushes {
            for i in 0..nodes {
                let action = if round == 0 { 0 } else { rng.below(10) };
                match action {
                    0..=2 => {
                        let labels = labels(&mut rng);
                        let record = record(&mut rng, i);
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
        if flushes == 1 || seed.is_multiple_of(2) {
            session.compact_l0(&Schema::empty()).await.unwrap();
        }
        {
            let snap = session.snapshot();
            compare_routes(&snap, seed, nodes).await;
        }
        // Unflushed writes: relabels, new labels and deletes in the memtable
        // win over the arrays of the SSTs below them.
        for i in 0..nodes {
            match rng.below(10) {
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
        {
            let snap = session.snapshot();
            compare_routes(&snap, seed ^ 0xabc, nodes).await;
        }
        // Flushed on top: overlapping SSTs, the newest one deciding.
        session.flush(Schema::empty()).await.unwrap();
        let snap = session.snapshot();
        compare_routes(&snap, seed ^ 0xdef, nodes).await;
    }
    assert!(
        label_member_stats().hits > hits_before,
        "no proof was answered from memory"
    );
    assert!(
        label_scan_postings_served() > served_before,
        "the posting scan route never ran"
    );
    assert!(label_members_cache_bytes() > 0);
    // The memory guard's reclaim releases the arrays with the other caches.
    namidb_storage::clear_shared_caches();
    assert_eq!(label_members_cache_bytes(), 0);
    set_label_members_for_tests(None);
    set_label_scan_postings_for_tests(None);
}

/// A label above the inline-load size is loaded in the background: the
/// first proofs read pages, later ones answer from memory, identically.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_large_label_is_loaded_in_the_background() {
    let _serial = SERIAL.lock().await;
    set_label_members_for_tests(Some(true));
    clear_label_members();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("lm-big").unwrap());
    let mut session = WriterSession::open(store, paths).await.unwrap();
    let nodes = namidb_storage::label_members::INLINE_LOAD_MAX + 3000;
    let mut rng = Rng(77);
    for i in 0..nodes {
        let mut labels = vec!["Big".to_string()];
        if i % 3 == 0 {
            labels.push("Small".to_string());
        }
        let record = record(&mut rng, i);
        session
            .upsert_node_with_labels(labels, nid(i), &record)
            .unwrap();
    }
    for i in (0..nodes).step_by(7) {
        session.tombstone_node("Big", nid(i)).unwrap();
    }
    session.commit_batch().await.unwrap();
    session.flush(Schema::empty()).await.unwrap();
    session.compact_l0(&Schema::empty()).await.unwrap();
    let snap = session.snapshot();
    let ids: Vec<NodeId> = (0..nodes + 50).step_by(3).map(nid).collect();
    let wanted = vec!["Big".to_string()];
    let before = label_member_stats();
    let first = snap
        .try_batch_nodes_have_labels(&wanted, &ids)
        .await
        .unwrap();
    let mut loaded = false;
    for _ in 0..200 {
        if label_member_stats().loads > before.loads {
            loaded = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(loaded, "the background load never landed");
    assert!(label_member_stats().background_loads > before.background_loads);
    let hits = label_member_stats().hits;
    let second = snap
        .try_batch_nodes_have_labels(&wanted, &ids)
        .await
        .unwrap();
    assert!(label_member_stats().hits > hits, "not answered from memory");
    assert_eq!(first, second);
    let whole = snap.batch_lookup_nodes("", &ids).await.unwrap();
    let truth: Vec<bool> = whole
        .iter()
        .map(|view| {
            view.as_ref()
                .is_some_and(|view| view.labels.contains("Big"))
        })
        .collect();
    assert_eq!(second, Some(truth));
    set_label_members_for_tests(None);
}

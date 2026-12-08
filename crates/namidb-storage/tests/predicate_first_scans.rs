//! Predicate-first label scans and the decoded index-page cache (3.7).
//!
//! On random graphs spread over several SSTs, some written with node key
//! columns and some without (a mixed store), with relabels, type changes,
//! explicit nulls, tombstones, compactions and unflushed writes on top:
//!
//! * label scans that test their predicates on the projected property reads
//!   before building a node must return exactly the rows of the scans that
//!   read every candidate whole (`NAMIDB_SCAN_PREDICATE_FIRST=0`);
//! * unique and equality index probes answered from decoded index pages
//!   must equal the probes that read and parse every page
//!   (`NAMIDB_INDEX_PAGE_CACHE=0`), cold and warm.

use std::collections::BTreeMap;
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::{NamespaceId, NodeId, Value};
use namidb_storage::read::{set_scan_predicate_first_for_tests, NodeView, Snapshot};
use namidb_storage::sst::nodes::property_pages::set_node_key_columns_for_tests;
use namidb_storage::sst::{ScanPredicate, StatScalar};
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

/// `Rare` stays a small share of the rows (the posting scan route); the
/// others are large enough for the structural and sidecar routes.
const LABELS: [&str; 4] = ["Person", "Post", "Tag", "Rare"];

fn nid(i: u64) -> NodeId {
    NodeId::from_uuid(Uuid::from_bytes(
        ((i as u128 + 1) << 64 | 0x5c4e).to_be_bytes(),
    ))
}

fn schema() -> Schema {
    let props = || {
        vec![
            PropertyDef::new("uid", DataType::Utf8, true)
                .unwrap()
                .with_unique(true),
            PropertyDef::new("team", DataType::Utf8, true)
                .unwrap()
                .with_indexed(true),
        ]
    };
    let mut builder = SchemaBuilder::new();
    for label in LABELS {
        builder = builder
            .label(LabelDef {
                name: label.into(),
                properties: props(),
            })
            .unwrap();
    }
    builder.build()
}

fn record(rng: &mut Rng, i: u64, phase: u64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("uid".to_string(), Value::Str(format!("u{i}")));
    if rng.below(6) != 0 {
        properties.insert(
            "team".to_string(),
            Value::Str(format!("t{}", rng.below(12))),
        );
    }
    if rng.below(5) != 0 {
        let name = match rng.below(10) {
            0 => Value::Null,
            1 => Value::Str("long ".repeat(20)),
            _ => Value::Str(format!("n{}", rng.below(8))),
        };
        properties.insert("name".to_string(), name);
    }
    if rng.below(4) != 0 {
        // The type of `score` changes from phase to phase.
        let score = match (phase % 3, rng.below(12)) {
            (_, 0) => Value::Null,
            (_, 1) => Value::F64(f64::NAN),
            (1, _) => Value::F64(rng.below(100) as f64 / 2.0),
            (2, 2) => Value::Str(format!("s{}", rng.below(5))),
            _ => Value::I64(rng.below(100) as i64),
        };
        properties.insert("score".to_string(), score);
    }
    if rng.below(3) != 0 {
        properties.insert("flag".to_string(), Value::Bool(rng.below(2) == 0));
    }
    if rng.below(3) != 0 {
        properties.insert("day".to_string(), Value::Date(rng.below(400) as i32 - 200));
    }
    NodeWriteRecord {
        properties,
        schema_version: 0,
        ..Default::default()
    }
}

fn labels(rng: &mut Rng) -> Vec<String> {
    let mut out = Vec::new();
    for label in &LABELS[..3] {
        if rng.below(3) == 0 {
            out.push(label.to_string());
        }
    }
    if rng.below(30) == 0 {
        out.push("Rare".to_string());
    }
    if out.is_empty() {
        out.push(LABELS[rng.below(3) as usize].to_string());
    }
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

fn predicate_sets() -> Vec<Vec<ScanPredicate>> {
    let col = |c: &str| c.to_string();
    vec![
        vec![ScanPredicate::Eq {
            column: col("name"),
            value: StatScalar::Utf8("n3".into()),
        }],
        vec![ScanPredicate::Gt {
            column: col("score"),
            value: StatScalar::Int64(40),
        }],
        vec![ScanPredicate::LtEq {
            column: col("score"),
            value: StatScalar::Float64(20.5),
        }],
        vec![ScanPredicate::Eq {
            column: col("score"),
            value: StatScalar::Float64(12.0),
        }],
        vec![ScanPredicate::In {
            column: col("name"),
            values: vec![StatScalar::Utf8("n1".into()), StatScalar::Utf8("n6".into())],
        }],
        vec![ScanPredicate::IsNull {
            column: col("name"),
        }],
        vec![ScanPredicate::IsNotNull {
            column: col("score"),
        }],
        vec![ScanPredicate::Eq {
            column: col("flag"),
            value: StatScalar::Bool(true),
        }],
        // A date column compared with an integer: no value qualifies.
        vec![ScanPredicate::Lt {
            column: col("day"),
            value: StatScalar::Int64(0),
        }],
        vec![
            ScanPredicate::GtEq {
                column: col("score"),
                value: StatScalar::Int64(10),
            },
            ScanPredicate::Lt {
                column: col("score"),
                value: StatScalar::Int64(60),
            },
            ScanPredicate::IsNotNull {
                column: col("name"),
            },
        ],
        vec![ScanPredicate::Eq {
            column: col("missing"),
            value: StatScalar::Int64(1),
        }],
    ]
}

async fn scans(snap: &Snapshot<'_>) -> Vec<String> {
    let mut out = Vec::new();
    let projections: [Option<&[&str]>; 4] =
        [Some(&["name"]), Some(&["uid", "score"]), Some(&[]), None];
    for label in LABELS.iter().chain(["Nowhere"].iter()) {
        for projection in projections {
            let projection: Option<Vec<String>> =
                projection.map(|p| p.iter().map(|p| p.to_string()).collect());
            for predicates in predicate_sets() {
                let rows = snap
                    .scan_label_with_predicates_and_projection(
                        label,
                        &predicates,
                        projection.as_deref(),
                    )
                    .await
                    .unwrap();
                out.push(format!(
                    "scan {label} {projection:?} {predicates:?} {:?}",
                    summary(&rows)
                ));
                for limit in [1, 3] {
                    let limited = snap
                        .scan_label_with_predicates_and_projection_limited(
                            label,
                            &predicates,
                            projection.as_deref(),
                            limit,
                        )
                        .await
                        .unwrap();
                    out.push(format!(
                        "limited {label} {limit} {projection:?} {predicates:?} {:?}",
                        summary(&limited)
                    ));
                }
            }
        }
    }
    out
}

/// The same scans with predicate-first on (three times: the projected
/// structures are built on demand; the last with the label ids paged from
/// the sidecar instead of the in-memory label arrays) and off.
async fn compare_scans(snap: &Snapshot<'_>) {
    set_scan_predicate_first_for_tests(Some(false));
    let whole = scans(snap).await;
    set_scan_predicate_first_for_tests(Some(true));
    for round in 0..3 {
        namidb_storage::label_members::set_label_members_for_tests(Some(round < 2));
        let first = scans(snap).await;
        assert_eq!(whole.len(), first.len());
        for (a, b) in whole.iter().zip(first.iter()) {
            assert_eq!(a, b, "predicate-first scan differs (round {round})");
        }
    }
    namidb_storage::label_members::set_label_members_for_tests(None);
}

/// Every index probe shape over random keys, as comparable strings.
async fn probes(snap: &Snapshot<'_>, rng: &mut Rng, nodes: u64) -> Vec<String> {
    let mut out = Vec::new();
    for _ in 0..40 {
        let label = LABELS[rng.below(4) as usize];
        let uid = format!("u{}", rng.below(nodes + 10));
        let team = format!("t{}", rng.below(14));
        let one = snap
            .lookup_node_by_property(label, "uid", &uid)
            .await
            .unwrap()
            .map(|view| view.id);
        out.push(format!("unique {label} {uid} {one:?}"));
        let ids = snap
            .indexed_node_ids_by_property_value(label, "uid", &Value::Str(uid.clone()))
            .await
            .unwrap();
        out.push(format!("ids {label} {uid} {ids:?}"));
        let mut many: Vec<NodeId> = snap
            .lookup_nodes_by_property(label, "team", &team)
            .await
            .unwrap()
            .into_iter()
            .map(|view| view.id)
            .collect();
        many.sort();
        out.push(format!("equality {label} {team} {many:?}"));
        let ids = snap
            .indexed_node_ids_by_property_value(label, "team", &Value::Str(team.clone()))
            .await
            .unwrap();
        out.push(format!("team ids {label} {team} {ids:?}"));
        let wanted: Vec<String> = (0..5)
            .map(|_| format!("u{}", rng.below(nodes + 10)))
            .collect();
        let batch: Vec<Option<NodeId>> = snap
            .batch_lookup_nodes_by_property(label, "uid", &wanted)
            .await
            .unwrap()
            .into_iter()
            .map(|view| view.map(|view| view.id))
            .collect();
        out.push(format!("batch {label} {wanted:?} {batch:?}"));
        let teams: Vec<String> = (0..3).map(|_| format!("t{}", rng.below(14))).collect();
        let multi: Vec<Vec<NodeId>> = snap
            .batch_lookup_nodes_by_property_multi(label, "team", &teams)
            .await
            .unwrap()
            .into_iter()
            .map(|group| {
                let mut ids: Vec<NodeId> = group.into_iter().map(|view| view.id).collect();
                ids.sort();
                ids
            })
            .collect();
        out.push(format!("multi {label} {teams:?} {multi:?}"));
    }
    out
}

/// The same probes through the paged reads, then through the decoded pages
/// twice (the first fills them, the second answers from them).
async fn compare_probes(snap: &Snapshot<'_>, seed: u64, nodes: u64) {
    namidb_storage::set_index_page_cache_for_tests(Some(false));
    let paged = probes(snap, &mut Rng(seed), nodes).await;
    namidb_storage::set_index_page_cache_for_tests(Some(true));
    let filling = probes(snap, &mut Rng(seed), nodes).await;
    let warm = probes(snap, &mut Rng(seed), nodes).await;
    for (name, other) in [("filling", &filling), ("warm", &warm)] {
        assert_eq!(paged.len(), other.len());
        for (a, b) in paged.iter().zip(other.iter()) {
            assert_eq!(a, b, "{name} decoded-page probe differs");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn predicate_first_scans_and_decoded_probes_match_on_random_mixed_stores() {
    let filtered_before = namidb_storage::read::projected_read_filtered();
    let (hits_before, _) = namidb_storage::index_page_cache_counts();
    for seed in 1..=6u64 {
        let mut rng = Rng(0x51a7_c0de_9e37_79b9 ^ seed.wrapping_mul(0x2545_f491_4f6c_dd1d));
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new("tenants", NamespaceId::new(format!("pf-{seed}")).unwrap());
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let nodes = 300 + rng.below(500);
        let phases = 2 + rng.below(3);
        for phase in 0..phases {
            // A mixed store: each phase writes with key columns on or off.
            set_node_key_columns_for_tests(Some((seed + phase) % 3 != 0));
            for i in 0..nodes {
                let action = if phase == 0 { 0 } else { rng.below(10) };
                match action {
                    0..=3 => {
                        let labels = labels(&mut rng);
                        let record = record(&mut rng, i, phase);
                        session
                            .upsert_node_with_labels(labels, nid(i), &record)
                            .unwrap();
                    }
                    4 => {
                        session.tombstone_node("Person", nid(i)).unwrap();
                    }
                    _ => {}
                }
            }
            session.commit_batch().await.unwrap();
            session.flush(schema()).await.unwrap();
            if rng.below(3) == 0 {
                drop(session);
                session = WriterSession::open(store.clone(), paths.clone())
                    .await
                    .unwrap();
            }
        }
        // Overlapping SSTs (several flushes), then one compacted generation.
        {
            let snap = session.snapshot();
            compare_scans(&snap).await;
            compare_probes(&snap, seed, nodes).await;
        }
        session.compact_l0(&schema()).await.unwrap();
        {
            let snap = session.snapshot();
            compare_scans(&snap).await;
            compare_probes(&snap, seed ^ 0x11, nodes).await;
        }
        // Unflushed writes that change or remove the tested properties,
        // relabel nodes and delete them, over the compacted SSTs.
        for i in 0..nodes {
            match rng.below(8) {
                0 => {
                    let record = record(&mut rng, i, phases);
                    session
                        .upsert_node_with_labels(labels(&mut rng), nid(i), &record)
                        .unwrap();
                }
                1 => {
                    session.tombstone_node("Person", nid(i)).unwrap();
                }
                _ => {}
            }
        }
        session.commit_batch().await.unwrap();
        {
            let snap = session.snapshot();
            compare_scans(&snap).await;
            compare_probes(&snap, seed ^ 0x22, nodes).await;
        }
        session.flush(schema()).await.unwrap();
        let snap = session.snapshot();
        compare_scans(&snap).await;
        compare_probes(&snap, seed ^ 0x33, nodes).await;
    }
    assert!(
        namidb_storage::read::projected_read_filtered() > filtered_before,
        "no scan tested its predicates on a projected read"
    );
    let (hits_after, _) = namidb_storage::index_page_cache_counts();
    assert!(
        hits_after > hits_before,
        "no probe was answered from decoded pages"
    );
    assert!(namidb_storage::index_page_cache_bytes() > 0);
    // The memory guard's reclaim releases the decoded pages.
    namidb_storage::clear_shared_caches();
    assert_eq!(namidb_storage::index_page_cache_bytes(), 0);
    set_node_key_columns_for_tests(None);
    set_scan_predicate_first_for_tests(None);
    namidb_storage::set_index_page_cache_for_tests(None);
}

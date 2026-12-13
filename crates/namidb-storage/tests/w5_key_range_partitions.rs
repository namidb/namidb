//! 3.8 W5 (ingest-stall fix 10): key-range merges
//! (`NAMIDB_COMPACTION_KEY_RANGE_PARTITIONS=1`) keep every read exact.
//!
//! A sustained load appends new nodes and relationships (UUIDv7 ids, so new
//! keys land past the stored ones), and every few rounds rewrites, deletes
//! and relinks old ones, whose keys fall inside stored ranges. After every
//! compaction pass, point lookups, label counts, label scans and both edge
//! directions must read exactly as a model, and inside every level the SSTs
//! of a bucket must have disjoint key ranges. Small level budgets, a small
//! partition size and an L0 cap of 4 make the planner take every path:
//! key-range merges into the base, coalescing, leveled-lite merges where
//! they are cheaper, and capped L0 runs.
//!
//! One test per binary: it sets process-wide compaction settings.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::manifest::{SstKind, SstLevel};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn node(version: u64, ordinal: usize) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("version".into(), Value::I64(version as i64));
    properties.insert(
        "body".into(),
        Value::Str(format!(
            "doc {ordinal} at version {version} {}",
            "x".repeat(40)
        )),
    );
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn edge(version: u64) -> EdgeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("version".into(), Value::I64(version as i64));
    EdgeWriteRecord {
        properties,
        schema_version: 1,
    }
}

fn version<P: namidb_core::prop_map::PropLookup<Value> + ?Sized>(properties: &P) -> Option<u64> {
    match properties.lookup("version") {
        Some(Value::I64(v)) => Some(*v as u64),
        _ => None,
    }
}

#[derive(Default)]
struct Model {
    ids: Vec<NodeId>,
    /// node ordinal -> version (None: deleted)
    nodes: BTreeMap<usize, Option<u64>>,
    /// (src ordinal, dst ordinal) -> version (None: deleted)
    edges: BTreeMap<(usize, usize), Option<u64>>,
}

/// xorshift, so the run is the same every time.
struct Rng(u64);
impl Rng {
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % bound as u64) as usize
    }
}

async fn check(writer: &WriterSession, model: &Model, phase: &str) {
    let snapshot = writer.snapshot();
    for (ordinal, id) in model.ids.iter().enumerate() {
        let got = snapshot
            .lookup_node("Doc", *id)
            .await
            .unwrap()
            .and_then(|view| version(&*view.properties));
        assert_eq!(
            got,
            model.nodes.get(&ordinal).copied().flatten(),
            "{phase}: node {ordinal}"
        );
    }
    let live = model.nodes.values().filter(|v| v.is_some()).count() as u64;
    assert_eq!(
        snapshot.count_nodes(Some("Doc")).await.unwrap(),
        live,
        "{phase}: count"
    );
    let scanned = snapshot.scan_label("Doc").await.unwrap();
    assert_eq!(scanned.len() as u64, live, "{phase}: scan");
    let index: BTreeMap<NodeId, usize> = model
        .ids
        .iter()
        .enumerate()
        .map(|(ordinal, id)| (*id, ordinal))
        .collect();
    for view in &scanned {
        let ordinal = index[&view.id];
        assert_eq!(
            version(&*view.properties),
            model.nodes.get(&ordinal).copied().flatten(),
            "{phase}: scanned node {ordinal}"
        );
    }
    // Edges, both directions, for every node.
    let mut out_expected: BTreeMap<usize, BTreeSet<(usize, u64)>> = BTreeMap::new();
    let mut in_expected: BTreeMap<usize, BTreeSet<(usize, u64)>> = BTreeMap::new();
    for (&(src, dst), v) in &model.edges {
        if let Some(v) = v {
            out_expected.entry(src).or_default().insert((dst, *v));
            in_expected.entry(dst).or_default().insert((src, *v));
        }
    }
    for (ordinal, id) in model.ids.iter().enumerate() {
        let out: BTreeSet<(usize, u64)> = snapshot
            .out_edges("LINK", *id)
            .await
            .unwrap()
            .edges
            .iter()
            .map(|e| (index[&e.dst], version(&e.properties).unwrap()))
            .collect();
        assert_eq!(
            out,
            out_expected.remove(&ordinal).unwrap_or_default(),
            "{phase}: out edges of {ordinal}"
        );
        let inbound: BTreeSet<(usize, u64)> = snapshot
            .in_edges("LINK", *id)
            .await
            .unwrap()
            .edges
            .iter()
            .map(|e| (index[&e.src], version(&e.properties).unwrap()))
            .collect();
        assert_eq!(
            inbound,
            in_expected.remove(&ordinal).unwrap_or_default(),
            "{phase}: in edges of {ordinal}"
        );
    }
}

/// Inside each level >= 1 of each bucket, key ranges are disjoint.
/// Returns the largest number of SSTs one level of one bucket holds.
type LevelRanges = BTreeMap<(String, String, u32), Vec<([u8; 16], [u8; 16])>>;

fn assert_levels_disjoint(writer: &WriterSession, phase: &str) -> usize {
    let snapshot = writer.snapshot();
    let mut levels: LevelRanges = BTreeMap::new();
    for d in &snapshot.manifest().manifest.ssts {
        if !matches!(
            d.kind,
            SstKind::Nodes | SstKind::EdgesFwd | SstKind::EdgesInv
        ) || d.level == SstLevel::L0
        {
            continue;
        }
        levels
            .entry((format!("{:?}", d.kind), d.scope.clone(), d.level.as_u32()))
            .or_default()
            .push((d.min_key, d.max_key));
    }
    let mut widest = 0;
    for (bucket, mut ranges) in levels {
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            assert!(
                pair[0].1 < pair[1].0,
                "{phase}: {bucket:?} holds overlapping SSTs"
            );
        }
        widest = widest.max(ranges.len());
    }
    widest
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn key_range_merges_keep_every_read_exact_under_appends_rewrites_and_deletes() {
    std::env::set_var("NAMIDB_COMPACTION_KEY_RANGE_PARTITIONS", "1");
    std::env::set_var("NAMIDB_COMPACTION_PARTITION_BYTES", "65536");
    std::env::set_var("NAMIDB_COMPACTION_BASE_BYTES", "16384");
    std::env::set_var("NAMIDB_COMPACTION_LEVEL_RATIO", "4");
    std::env::set_var("NAMIDB_COMPACTION_MAX_L0_INPUTS", "4");
    let before = namidb_storage::compact::key_range_merges();

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("w5-key-range").unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let mut model = Model::default();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut widest = 0;
    const ROUNDS: u64 = 36;
    for round in 1..=ROUNDS {
        // Two flushes in some rounds, so L0 sometimes exceeds the cap of 4
        // before the pass.
        let flushes = if round % 4 == 0 { 3 } else { 1 };
        for _ in 0..flushes {
            // Appends: new nodes, each linked to an earlier node.
            for _ in 0..40 {
                let ordinal = model.ids.len();
                let id = NodeId::new();
                model.ids.push(id);
                writer
                    .upsert_node("Doc", id, &node(round, ordinal))
                    .unwrap();
                model.nodes.insert(ordinal, Some(round));
                if ordinal > 0 {
                    let dst = rng.below(ordinal);
                    writer
                        .upsert_edge("LINK", id, model.ids[dst], &edge(round))
                        .unwrap();
                    model.edges.insert((ordinal, dst), Some(round));
                }
            }
            // Every third round: rewrite, delete and relink old keys, which
            // fall inside stored key ranges.
            if round % 3 == 0 {
                let known = model.ids.len();
                for _ in 0..12 {
                    let ordinal = rng.below(known);
                    let id = model.ids[ordinal];
                    if rng.below(4) == 0 {
                        writer.tombstone_node("Doc", id).unwrap();
                        model.nodes.insert(ordinal, None);
                    } else {
                        writer
                            .upsert_node("Doc", id, &node(round + 1000, ordinal))
                            .unwrap();
                        model.nodes.insert(ordinal, Some(round + 1000));
                    }
                    let dst = rng.below(known);
                    if dst != ordinal {
                        writer
                            .upsert_edge("LINK", id, model.ids[dst], &edge(round + 1000))
                            .unwrap();
                        model.edges.insert((ordinal, dst), Some(round + 1000));
                    }
                }
                let live_edges: Vec<(usize, usize)> = model
                    .edges
                    .iter()
                    .filter(|(_, v)| v.is_some())
                    .map(|(k, _)| *k)
                    .collect();
                for _ in 0..4 {
                    let (src, dst) = live_edges[rng.below(live_edges.len())];
                    writer
                        .tombstone_edge("LINK", model.ids[src], model.ids[dst])
                        .unwrap();
                    model.edges.insert((src, dst), None);
                }
            }
            writer.commit_batch().await.unwrap();
            let schema = writer.snapshot().manifest().manifest.schema.clone();
            writer.flush(schema).await.unwrap();
        }
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.compact_l0(&schema).await.unwrap();
        let phase = format!("round {round}");
        widest = widest.max(assert_levels_disjoint(&writer, &phase));
        check(&writer, &model, &phase).await;
    }
    // Drain what is left and check once more.
    for pass in 0..8 {
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.compact_l0(&schema).await.unwrap();
        let phase = format!("drain pass {pass}");
        widest = widest.max(assert_levels_disjoint(&writer, &phase));
    }
    check(&writer, &model, "after the drain").await;
    for name in [
        "NAMIDB_COMPACTION_KEY_RANGE_PARTITIONS",
        "NAMIDB_COMPACTION_PARTITION_BYTES",
        "NAMIDB_COMPACTION_BASE_BYTES",
        "NAMIDB_COMPACTION_LEVEL_RATIO",
        "NAMIDB_COMPACTION_MAX_L0_INPUTS",
    ] {
        std::env::remove_var(name);
    }
    let merges = namidb_storage::compact::key_range_merges() - before;
    eprintln!(
        "key-range merges {merges}; most SSTs in one level of one bucket {widest}; \
         nodes {} edges {}",
        model.ids.len(),
        model.edges.len()
    );
    assert!(merges >= 10, "key-range merges planned: {merges}");
    assert!(
        widest >= 2,
        "a level holds several SSTs with disjoint key ranges"
    );
}

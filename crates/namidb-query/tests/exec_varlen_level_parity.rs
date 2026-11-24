//! Variable-length and windowed single-hop expansion: the 3.6 paths return
//! exactly the 3.5.4 rows, in the same order.
//!
//! * Variable-length expansions run level by level over a window of seeds
//!   (one batched adjacency read and endpoint resolution per level) instead
//!   of seed by seed and step by step.
//! * An unreferenced or identity-only variable-length target is proven by
//!   id (existence to traverse, labels to emit) instead of hydrated.
//! * A single-hop window whose endpoints outgrow one batch is cut into
//!   sub-windows instead of resolving per seed, and windows batch even when
//!   the edge type holds a hub.
//!
//! Every query runs with every switch off (the 3.5.4 paths) and on, and the
//! two row sequences must be identical. The graph mixes labels, multi-label
//! nodes, two edge types, cycles and self-loops, a hub, dangling edges to
//! tombstoned nodes, and flushed plus memtable data.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::graph_routes::{self, set_switches_for_tests};
use namidb_query::{
    execute, execute_with_limits, lower, optimize, parse, Params, RuntimeValue, StatsCatalog,
};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn rec(n: i64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("n".to_string(), CoreValue::I64(n));
    properties.insert(
        "body".to_string(),
        CoreValue::Str(format!("text-{n}-").repeat(8)),
    );
    NodeWriteRecord {
        properties,
        schema_version: 0,
        ..Default::default()
    }
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % bound
    }
}

/// `nodes` nodes `n0..`: every 5th is `B`, every 7th `A:B`, the rest `A`.
/// Each node has `degree` `R` edges and one `S` edge to pseudo-random
/// targets (self-loops included); node 0 is an `R` hub of degree `hub`.
/// A few nodes are tombstoned after their edges exist. The first 70 % of
/// writes are flushed.
async fn graph(name: &str, nodes: usize, degree: usize, hub: usize) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let ids: Vec<NodeId> = (0..nodes).map(|_| NodeId::new()).collect();
    let mut rng = Lcg(nodes as u64 * 31 + degree as u64);
    let flush_at = nodes * 7 / 10;
    for (i, id) in ids.iter().enumerate() {
        let labels: Vec<String> = if i % 7 == 0 {
            vec!["A".into(), "B".into()]
        } else if i % 5 == 0 {
            vec!["B".into()]
        } else {
            vec!["A".into()]
        };
        w.upsert_node_with_labels(labels, *id, &rec(i as i64))
            .unwrap();
        let fan = if i == 0 { hub } else { degree };
        for _ in 0..fan {
            let t = ids[rng.next(nodes)];
            w.upsert_edge("R", *id, t, &EdgeWriteRecord::default())
                .unwrap();
        }
        let t = ids[rng.next(nodes)];
        w.upsert_edge("S", *id, t, &EdgeWriteRecord::default())
            .unwrap();
        if i + 1 == flush_at {
            w.commit_batch().await.unwrap();
            let schema = w.schema().clone();
            w.flush(schema).await.unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    // Dangling edges: tombstone a few connected nodes.
    for i in [3usize, 11, nodes / 2] {
        let label = if i % 7 == 0 {
            "A"
        } else if i % 5 == 0 {
            "B"
        } else {
            "A"
        };
        w.tombstone_node(label, ids[i]).unwrap();
    }
    w.commit_batch().await.unwrap();
    w
}

async fn run(w: &WriterSession, q: &str, mask: u16) -> Vec<String> {
    set_switches_for_tests(Some(mask));
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &catalog);
    let rows = execute(&plan, &snap, &Params::new()).await;
    set_switches_for_tests(None);
    rows.unwrap_or_else(|e| panic!("{q}: {e}"))
        .into_iter()
        .map(|row| format!("{:?}", row.bindings))
        .collect()
}

async fn parity(w: &WriterSession, q: &str) -> usize {
    let old = run(w, q, graph_routes::ALL_OFF).await;
    let new = run(w, q, graph_routes::ALL_ON).await;
    assert_eq!(old.len(), new.len(), "row count differs for {q}");
    assert!(old == new, "rows (or their order) differ for {q}");
    old.len()
}

const VARLEN: &[&str] = &[
    "MATCH (a:A)-[:R*1..3]->(c) RETURN count(*) AS n",
    "MATCH (a:A)-[:R*1..3]->(c) RETURN count(DISTINCT c) AS n",
    "MATCH (a:A)-[:R*2]->(c) RETURN count(*) AS n",
    "MATCH (a:A)-[:R*2]->(c:B) RETURN count(*) AS n",
    "MATCH (a:A)-[:R*1..2]->(c:A:B) RETURN a.n AS a, c.n AS c",
    "MATCH (a:A)-[:R*1..2]->(c) RETURN a.n AS a, c.n AS c",
    "MATCH (a:B)-[:R*0..2]->(c) RETURN a.n AS a, c.n AS c",
    "MATCH (a:B)-[:R*0..2]->(c:B) RETURN a.n AS a, c.n AS c",
    "MATCH (a:A)-[:R*2..2]-(c) RETURN a.n AS a, c.n AS c",
    "MATCH (a:B)-[:R|S*1..3]-(c:A) RETURN a.n AS a, id(c) AS c",
    "MATCH (a:B)-[rs:R*1..2]->(c) RETURN a.n AS a, size(rs) AS k, c.n AS c",
    "MATCH p = (a:B)-[:R*1..2]->(c) RETURN [x IN nodes(p) | x.n] AS ns",
    "MATCH (a:B)-[:R*1..2]->(b)-[:R*1..2]->(c) RETURN a.n AS a, b.n AS b, c.n AS c",
    "MATCH (a:B) OPTIONAL MATCH (a)-[:S*2..3]->(c:B) RETURN a.n AS a, c.n AS c",
    "MATCH (a:B)-[:R]->(b) MATCH (a)-[:R*1..3]->(b) RETURN a.n AS a, b.n AS b",
    "MATCH (a:A)-[:R*1..3]->(a) RETURN a.n AS a",
    "MATCH (a:B)-[r:R]->(b), (a)-[:R*1..3]->(c) RETURN a.n AS a, b.n AS b, c.n AS c",
    "MATCH (a:A)-[:R*1..2]->(c) RETURN c LIMIT 40",
    "MATCH (a:A)-[:R*1..3]->(c) RETURN c.n AS c LIMIT 1000",
    "MATCH (a)-[:S*1..2]->(c) RETURN count(*) AS n",
];

const SINGLE: &[&str] = &[
    "MATCH (a:A)-[:R]->(c) RETURN count(*) AS n",
    "MATCH (a:A)-[:R]->(c:B) RETURN count(c) AS n",
    "MATCH (a:A)-[:R]->(c) RETURN a.n AS a, c.n AS c",
    "MATCH (a:A)-[:R]->(c:A:B) RETURN a.n AS a, c AS c",
    "MATCH (a:A)-[:R]-(c) RETURN a.n AS a, id(c) AS c",
];

#[tokio::test]
async fn small_graph_rows_match_3_5_4() {
    let w = graph("varlen-small", 120, 3, 40).await;
    for q in VARLEN.iter().chain(SINGLE) {
        let n = parity(&w, q).await;
        assert!(n > 0, "{q} must match something to mean anything");
    }
}

/// More seeds than one window (4,096), degree 14: windows, sub-windows,
/// and the level reads all cross their boundaries.
#[tokio::test]
async fn many_seeds_rows_match_3_5_4() {
    let w = graph("varlen-many", 6_000, 14, 2_000).await;
    let windows = graph_routes::counters();
    for q in [
        "MATCH (a:A)-[:R*2]->(c) RETURN count(*) AS n",
        "MATCH (a:A)-[:R*1..2]->(c:B) RETURN count(DISTINCT c) AS n",
        "MATCH (a:B)-[:R*1..2]->(c) RETURN a.n AS a, c.n AS c",
        "MATCH (a:A)-[:R]->(c) RETURN count(*) AS n",
        "MATCH (a:A)-[:R]->(c:B) RETURN a.n AS a, c.n AS c",
        "MATCH (a:A)-[:R]->(c) RETURN a.n AS a, id(c) AS c",
    ] {
        parity(&w, q).await;
    }
    let after = graph_routes::counters();
    assert!(after.varlen_level_windows > windows.varlen_level_windows);
    assert!(after.expand_subwindows > windows.expand_subwindows);
    assert!(after.multihop_stub_levels > windows.multihop_stub_levels);
}

/// A count over a variable-length pattern hydrates no node at all.
#[tokio::test]
async fn varlen_count_hydrates_nothing() {
    let w = graph("varlen-hydration", 400, 4, 20).await;
    // Flush everything so the existence proofs read sidecars only.
    let mut w = w;
    let schema = w.schema().clone();
    w.flush(schema).await.unwrap();
    for q in [
        "MATCH (a:A)-[:R*2]->(c) RETURN count(*) AS n",
        "MATCH (a:A)-[:R*1..3]->(c:B) RETURN count(c) AS n",
        "MATCH (a:A)-[:R*1..2]->(c) RETURN count(DISTINCT c) AS n",
    ] {
        parity(&w, q).await;
        let before = graph_routes::thread_expand_hydrated_ids();
        run(&w, q, graph_routes::ALL_ON).await;
        let hydrated = graph_routes::thread_expand_hydrated_ids() - before;
        assert_eq!(hydrated, 0, "{q} hydrated {hydrated} endpoints");
        let before = graph_routes::thread_expand_hydrated_ids();
        run(&w, q, graph_routes::ALL_OFF).await;
        assert!(
            graph_routes::thread_expand_hydrated_ids() > before,
            "3.5.4 hydrates the intermediates of {q}"
        );
    }
}

/// The level-synchronous path enforces the row cap and the deadline.
#[tokio::test]
async fn level_path_honours_row_cap_and_deadline() {
    let w = graph("varlen-limits", 1_500, 8, 100).await;
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let q = "MATCH (a:A)-[:R*1..3]->(c) RETURN a.n AS a, c.n AS c";
    let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &catalog);
    set_switches_for_tests(Some(graph_routes::ALL_ON));
    let capped = execute_with_limits(&plan, &snap, &Params::new(), None, Some(10_000)).await;
    let expired = execute_with_limits(
        &plan,
        &snap,
        &Params::new(),
        Some(std::time::Instant::now()),
        None,
    )
    .await;
    set_switches_for_tests(None);
    assert!(
        matches!(capped, Err(namidb_query::ExecError::RowCap(10_000))),
        "{capped:?}"
    );
    assert!(
        matches!(expired, Err(namidb_query::ExecError::Timeout)),
        "{expired:?}"
    );
    let _ = RuntimeValue::Null;
}

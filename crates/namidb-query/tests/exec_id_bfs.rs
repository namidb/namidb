//! 3.7: the single-pair bidirectional shortest-path search over partner ids
//! (`exec::walker::id_bfs`, `NAMIDB_ID_BFS`).
//!
//! Random graphs with two relationship types, self-loops, relationship
//! properties, deleted relationships and deleted nodes (relationships left
//! dangling), flushed and compacted files and unflushed writes on top, read
//! once through the resident adjacency and once through the edge files.
//! Every single-pair statement runs with the id search on and off: the rows
//! must be equal in order (the same path chosen among equal-length ones, the
//! same relationship and node values), and the lengths must equal a
//! breadth-first search over a model of the graph. A type with parallel
//! relationships keeps the value search.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::walker::id_bfs;
use namidb_query::{execute, execute_write, lower, optimize, parse, Params, RuntimeValue};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// The graph as written: live relationships `(type, src k, dst k)` and the
/// nodes deleted under their relationships.
#[derive(Default)]
struct Model {
    rels: Vec<(&'static str, i64, i64)>,
    pairs: BTreeSet<(&'static str, i64, i64)>,
    dead: BTreeSet<i64>,
}

impl Model {
    fn steps(&self, node: i64, types: &[&str], dir: char) -> Vec<i64> {
        let mut out = Vec::new();
        for (t, s, d) in &self.rels {
            if !types.contains(t) {
                continue;
            }
            match dir {
                '>' if *s == node => out.push(*d),
                '<' if *d == node => out.push(*s),
                '-' if *s == node => out.push(*d),
                '-' if *d == node => out.push(*s),
                _ => {}
            }
        }
        out
    }

    /// Shortest length from `a` to `b` (a != b) over live nodes.
    fn shortest(&self, a: i64, b: i64, types: &[&str], dir: char) -> Option<usize> {
        let mut dist: BTreeMap<i64, usize> = BTreeMap::from([(a, 0)]);
        let mut queue = VecDeque::from([a]);
        while let Some(node) = queue.pop_front() {
            let here = dist[&node];
            for next in self.steps(node, types, dir) {
                if next == node || self.dead.contains(&next) || dist.contains_key(&next) {
                    continue;
                }
                dist.insert(next, here + 1);
                queue.push_back(next);
            }
        }
        dist.get(&b).copied()
    }
}

async fn open(name: &str) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    WriterSession::open(store, paths).await.unwrap()
}

async fn write(w: &mut WriterSession, text: &str) {
    let plan = lower(&parse(text).unwrap()).unwrap();
    execute_write(&plan, w, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    w.commit_batch().await.unwrap();
}

/// `count` new relationships between live nodes; with `parallel`, a pair may
/// repeat (a parallel relationship), otherwise each `(type, src, dst)` is new.
async fn add_rels(
    w: &mut WriterSession,
    model: &mut Model,
    rng: &mut Rng,
    nodes: i64,
    count: usize,
    parallel: bool,
) {
    let mut by_type: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    let mut added = 0;
    let mut tries = 0;
    while added < count && tries < count * 20 {
        tries += 1;
        let t = if rng.below(3) == 0 { "S" } else { "R" };
        let a = rng.below(nodes as u64) as i64;
        let b = if rng.below(25) == 0 {
            a
        } else {
            rng.below(nodes as u64) as i64
        };
        if model.dead.contains(&a) || model.dead.contains(&b) {
            continue;
        }
        if !model.pairs.insert((t, a, b)) && !parallel {
            continue;
        }
        let weight = rng.below(1000);
        by_type
            .entry(t)
            .or_default()
            .push(format!("[{a}, {b}, {weight}]"));
        model.rels.push((t, a, b));
        added += 1;
    }
    for (t, list) in by_type {
        for chunk in list.chunks(500) {
            write(
                w,
                &format!(
                    "UNWIND [{}] AS e MATCH (a:P {{k: e[0]}}), (b:P {{k: e[1]}}) \
                     CREATE (a)-[:{t} {{w: e[2]}}]->(b)",
                    chunk.join(", ")
                ),
            )
            .await;
        }
    }
}

/// Delete every `R` relationship of a few random pairs that have one.
async fn delete_rels(w: &mut WriterSession, model: &mut Model, rng: &mut Rng) {
    for _ in 0..6 {
        let rs: Vec<(i64, i64)> = model
            .rels
            .iter()
            .filter(|(t, _, _)| *t == "R")
            .map(|(_, s, d)| (*s, *d))
            .collect();
        if rs.is_empty() {
            return;
        }
        let (s, d) = rs[rng.below(rs.len() as u64) as usize];
        write(
            w,
            &format!("MATCH (:P {{k: {s}}})-[r:R]->(:P {{k: {d}}}) DELETE r"),
        )
        .await;
        model
            .rels
            .retain(|(t, a, b)| !(*t == "R" && *a == s && *b == d));
        model.pairs.remove(&("R", s, d));
    }
}

/// Delete a few nodes under their relationships (the relationships stay as
/// dangling rows): a path may not pass through them.
async fn delete_nodes(w: &mut WriterSession, model: &mut Model, rng: &mut Rng, nodes: i64) {
    for _ in 0..3 {
        let k = rng.below(nodes as u64) as i64;
        if model.dead.contains(&k) {
            continue;
        }
        let rows = read(w, &format!("MATCH (n:P {{k: {k}}}) RETURN n")).await;
        let id: NodeId = match rows[0].get("n") {
            Some(RuntimeValue::Node(n)) => n.id,
            other => panic!("node {k}: {other:?}"),
        };
        w.tombstone_node("P", id).unwrap();
        w.commit_batch().await.unwrap();
        model.dead.insert(k);
    }
}

async fn flush(w: &mut WriterSession) {
    let schema = w.snapshot().manifest().manifest.schema.clone();
    w.flush(schema).await.unwrap();
}

async fn compact(w: &mut WriterSession) {
    let schema = w.snapshot().manifest().manifest.schema.clone();
    w.compact_l0(&schema).await.unwrap();
}

async fn read(w: &WriterSession, query: &str) -> Vec<namidb_query::Row> {
    run(w, query, None).await.unwrap()
}

async fn run(
    w: &WriterSession,
    query: &str,
    on: Option<bool>,
) -> Result<Vec<namidb_query::Row>, String> {
    let snapshot = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    id_bfs::set_switch_for_tests(on);
    let out = execute(&plan, &snapshot, &Params::new()).await;
    id_bfs::set_switch_for_tests(None);
    out.map_err(|e| format!("{query}: {e}"))
}

/// The rows with the id search on, after asserting they equal (in order,
/// value for value, or as the same error) the rows with it off.
async fn same(w: &WriterSession, query: &str) -> Result<Vec<namidb_query::Row>, String> {
    let on = run(w, query, Some(true)).await;
    let off = run(w, query, Some(false)).await;
    assert_eq!(format!("{on:?}"), format!("{off:?}"), "`{query}`");
    on
}

fn path_len(row: &namidb_query::Row, column: &str) -> Option<usize> {
    match row.get(column) {
        Some(RuntimeValue::Path(trail)) => Some(trail.len() / 2),
        Some(RuntimeValue::Null) | None => None,
        other => panic!("{column}: {other:?}"),
    }
}

/// `(pattern, types, direction, upper bound)`.
const PATTERNS: &[(&str, &[&str], char, Option<usize>)] = &[
    ("-[:R*]-", &["R"], '-', None),
    ("-[:R*]->", &["R"], '>', None),
    ("<-[:R*]-", &["R"], '<', None),
    ("-[:R|S*..6]-", &["R", "S"], '-', Some(6)),
    ("<-[:S|R*1..3]-", &["R", "S"], '<', Some(3)),
    ("-[:R*..2]->", &["R"], '>', Some(2)),
    ("-[*]-", &["R", "S"], '-', None),
];

/// Checks `pairs` random pairs; returns how many searches answered over ids.
async fn check(w: &WriterSession, model: &Model, rng: &mut Rng, nodes: i64, pairs: usize) -> u64 {
    let before = id_bfs::searches();
    let live: Vec<i64> = (0..nodes).filter(|k| !model.dead.contains(k)).collect();
    for _ in 0..pairs {
        let a = live[rng.below(live.len() as u64) as usize];
        let b = live[rng.below(live.len() as u64) as usize];
        let anchors = format!("MATCH (a:P {{k: {a}}}), (b:P {{k: {b}}}) ");
        for (pattern, types, dir, bound) in PATTERNS {
            let want = if a == b {
                None
            } else {
                model
                    .shortest(a, b, types, *dir)
                    .filter(|len| bound.is_none_or(|max| *len <= max))
            };
            // The whole path: node and relationship values.
            let rows = same(
                w,
                &format!("{anchors}MATCH p = shortestPath((a){pattern}(b)) RETURN p"),
            )
            .await;
            if a != b {
                let rows = rows.unwrap();
                assert_eq!(
                    rows.first().and_then(|r| path_len(r, "p")),
                    want,
                    "{a}->{b} {pattern}"
                );
            }
            // Keys and weights along the path, and the length alone.
            same(
                w,
                &format!(
                    "{anchors}OPTIONAL MATCH p = shortestPath((a){pattern}(b)) \
                     RETURN [n IN nodes(p) | n.k] AS ks, \
                     [r IN relationships(p) | [type(r), r.w, startNode(r).k]] AS rs, \
                     CASE p IS NULL WHEN true THEN -1 ELSE length(p) END AS d"
                ),
            )
            .await
            .ok();
        }
        // The relationship list bound, no path variable.
        same(
            w,
            &format!(
                "{anchors}MATCH p = shortestPath((a)-[x:R|S*..5]-(b)) RETURN [r IN x | r.w] AS ws"
            ),
        )
        .await
        .ok();
    }
    id_bfs::searches() - before
}

async fn scenario(seed: u64, nodes: i64, rels: usize, parallel: bool, adjacency: bool) {
    std::env::set_var("NAMIDB_ADJACENCY", if adjacency { "1" } else { "0" });
    let mut w = open(&format!("idbfs-{seed}-{nodes}-{parallel}-{adjacency}")).await;
    let mut model = Model::default();
    let mut rng = Rng(seed);
    write(
        &mut w,
        &format!("UNWIND range(0, {}) AS k CREATE (:P {{k: k}})", nodes - 1),
    )
    .await;
    let pairs = if nodes > 100 { 4 } else { 6 };
    let mut id_searches = 0;
    // Memtable only.
    add_rels(&mut w, &mut model, &mut rng, nodes, rels, parallel).await;
    id_searches += check(&w, &model, &mut rng, nodes, pairs).await;
    // Flushed, more on top, some deleted.
    flush(&mut w).await;
    add_rels(&mut w, &mut model, &mut rng, nodes, rels / 3, parallel).await;
    delete_rels(&mut w, &mut model, &mut rng).await;
    id_searches += check(&w, &model, &mut rng, nodes, pairs).await;
    // Compacted, then unflushed writes and deleted nodes.
    flush(&mut w).await;
    compact(&mut w).await;
    add_rels(&mut w, &mut model, &mut rng, nodes, rels / 5, parallel).await;
    delete_rels(&mut w, &mut model, &mut rng).await;
    delete_nodes(&mut w, &mut model, &mut rng, nodes).await;
    id_searches += check(&w, &model, &mut rng, nodes, pairs).await;
    // Everything flushed.
    flush(&mut w).await;
    id_searches += check(&w, &model, &mut rng, nodes, pairs).await;
    if !parallel {
        assert!(id_searches > 0, "the id search must have run");
    }
}

/// A pattern type holding parallel relationships keeps the value search,
/// which returns the relationship's parallel ordinal; another type of the
/// same graph takes the id search.
async fn parallel_types_keep_the_value_search() {
    let mut w = open("idbfs-parallel").await;
    write(&mut w, "UNWIND range(0, 5) AS k CREATE (:P {k: k})").await;
    write(
        &mut w,
        "UNWIND range(0, 4) AS k MATCH (a:P {k: k}), (b:P {k: k + 1}) \
         CREATE (a)-[:R {w: k}]->(b), (a)-[:S {w: k}]->(b)",
    )
    .await;
    // A second R between 2 and 3.
    write(
        &mut w,
        "MATCH (a:P {k: 2}), (b:P {k: 3}) CREATE (a)-[:R {w: 99}]->(b)",
    )
    .await;
    flush(&mut w).await;
    let anchors = "MATCH (a:P {k: 0}), (b:P {k: 5}) ";
    let before = id_bfs::searches();
    let rows = same(
        &w,
        &format!(
            "{anchors}MATCH p = shortestPath((a)-[:R*]->(b)) \
             RETURN [r IN relationships(p) | r.w] AS ws"
        ),
    )
    .await
    .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(id_bfs::searches(), before, "R holds parallel relationships");
    same(
        &w,
        &format!("{anchors}MATCH p = shortestPath((a)-[:S*]->(b)) RETURN p"),
    )
    .await
    .unwrap();
    assert!(id_bfs::searches() > before, "S takes the id search");
}

/// One test function: the adjacency switch is read from the environment.
#[tokio::test]
async fn single_pair_shortest_paths_over_ids_answer_as_before() {
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "1");
    for adjacency in [true, false] {
        for seed in [5u64, 81, 4099] {
            scenario(seed, 28, 60, false, adjacency).await;
        }
        // Levels wider than one batched read (256 keys).
        scenario(17, 900, 3600, false, adjacency).await;
        // Parallel relationships.
        scenario(23, 24, 70, true, adjacency).await;
        parallel_types_keep_the_value_search().await;
    }
}

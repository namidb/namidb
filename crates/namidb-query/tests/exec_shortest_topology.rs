//! 3.7: shortest-path searches walk the topology and read only the returned
//! relationships whole (`exec::walker::shortest_topology`).
//!
//! Random graphs with two relationship types, parallel relationships,
//! self-loops, relationship properties, deleted relationships, flushed and
//! compacted files and an unflushed batch on top. Every statement runs with
//! the switch on and off; the rows must be equal in order (the same paths
//! chosen among equal-length ones, the same relationship values), and the
//! lengths and path counts must equal a brute-force search over a model of
//! the graph.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::walker::shortest_topology;
use namidb_query::{execute, execute_write, lower, optimize, parse, Params, RuntimeValue};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const NODES: i64 = 22;

/// The tests read a process-wide counter of relationship reads: one at a
/// time, so a plain `cargo test` run (one process, several threads) does not
/// count the other test's reads.
static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn parallel_edges_on() {
    static ON: std::sync::Once = std::sync::Once::new();
    ON.call_once(|| std::env::set_var("NAMIDB_PARALLEL_EDGES", "1"));
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// The graph as written: live relationships `(type, src k, dst k)`, one entry
/// per relationship (parallel ones repeat).
#[derive(Default)]
struct Model {
    rels: Vec<(&'static str, i64, i64)>,
}

impl Model {
    /// Steps out of `node` along `types` in `dir` ('>' stored direction,
    /// '<' reversed, '-' either): one entry per relationship (a self-loop
    /// once).
    fn steps(&self, node: i64, types: &[&str], dir: char) -> Vec<i64> {
        let mut out = Vec::new();
        for (t, s, d) in &self.rels {
            if !types.contains(t) {
                continue;
            }
            let forward = *s == node;
            let backward = *d == node;
            match dir {
                '>' if forward => out.push(*d),
                '<' if backward => out.push(*s),
                '-' if forward => out.push(*d),
                '-' if backward => out.push(*s),
                _ => {}
            }
        }
        out
    }

    /// Shortest length from `a` to `b` (a != b) and the number of shortest
    /// paths (relationships counted apart), `None` when unreachable.
    fn shortest(&self, a: i64, b: i64, types: &[&str], dir: char) -> Option<(usize, u64)> {
        let mut dist: BTreeMap<i64, usize> = BTreeMap::from([(a, 0)]);
        let mut ways: BTreeMap<i64, u64> = BTreeMap::from([(a, 1)]);
        let mut queue = VecDeque::from([a]);
        while let Some(node) = queue.pop_front() {
            let here = dist[&node];
            for next in self.steps(node, types, dir) {
                if next == node {
                    continue;
                }
                match dist.get(&next) {
                    None => {
                        dist.insert(next, here + 1);
                        ways.insert(next, ways[&node]);
                        queue.push_back(next);
                    }
                    Some(&d) if d == here + 1 => {
                        *ways.get_mut(&next).unwrap() += ways[&node];
                    }
                    _ => {}
                }
            }
        }
        dist.get(&b).map(|d| (*d, ways[&b]))
    }
}

async fn open(name: &str) -> WriterSession {
    parallel_edges_on();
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

async fn add_rels(w: &mut WriterSession, model: &mut Model, rng: &mut Rng, count: usize) {
    let mut by_type: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    for _ in 0..count {
        let t = if rng.below(3) == 0 { "S" } else { "R" };
        let a = rng.below(NODES as u64) as i64;
        // A few self-loops; parallel relationships come from repeats.
        let b = if rng.below(15) == 0 {
            a
        } else {
            rng.below(NODES as u64) as i64
        };
        let weight = rng.below(1000);
        by_type
            .entry(t)
            .or_default()
            .push(format!("[{a}, {b}, {weight}]"));
        model.rels.push((t, a, b));
    }
    for (t, list) in by_type {
        write(
            w,
            &format!(
                "UNWIND [{}] AS e MATCH (a:P {{k: e[0]}}), (b:P {{k: e[1]}}) \
                 CREATE (a)-[:{t} {{w: e[2]}}]->(b)",
                list.join(", ")
            ),
        )
        .await;
    }
}

/// Delete every `R` relationship of a few random pairs that have one.
async fn delete_some(w: &mut WriterSession, model: &mut Model, rng: &mut Rng) {
    for _ in 0..4 {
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

async fn run(w: &WriterSession, query: &str, on: bool) -> Result<Vec<namidb_query::Row>, String> {
    let snapshot = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    shortest_topology::set_switch_for_tests(Some(on));
    let out = execute(&plan, &snapshot, &Params::new()).await;
    shortest_topology::set_switch_for_tests(None);
    out.map_err(|e| format!("{query}: {e}"))
}

/// Rows with the switch on, after asserting they equal the rows with it off.
async fn same(w: &WriterSession, query: &str) -> Vec<namidb_query::Row> {
    let on = run(w, query, true).await.unwrap();
    let off = run(w, query, false).await.unwrap();
    assert_eq!(format!("{on:?}"), format!("{off:?}"), "`{query}`");
    on
}

fn int(row: &namidb_query::Row, column: &str) -> i64 {
    match row.get(column) {
        Some(RuntimeValue::Integer(n)) => *n,
        other => panic!("{column}: {other:?}"),
    }
}

fn path_len(row: &namidb_query::Row, column: &str) -> Option<usize> {
    match row.get(column) {
        Some(RuntimeValue::Path(trail)) => Some(trail.len() / 2),
        Some(RuntimeValue::Null) | None => None,
        other => panic!("{column}: {other:?}"),
    }
}

const PATTERNS: &[(&str, &[&str], char)] = &[
    ("-[:R*]-", &["R"], '-'),
    ("-[:R*]->", &["R"], '>'),
    ("<-[:R|S*]-", &["R", "S"], '<'),
    ("-[:R|S*..6]-", &["R", "S"], '-'),
];

async fn check(w: &WriterSession, model: &Model, rng: &mut Rng) {
    let searches = shortest_topology::searches();
    let fallbacks = shortest_topology::fallbacks();
    for _ in 0..8 {
        let a = rng.below(NODES as u64) as i64;
        let mut b = rng.below(NODES as u64) as i64;
        if b == a {
            b = (a + 1) % NODES;
        }
        for (pattern, types, dir) in PATTERNS {
            let want = model.shortest(a, b, types, *dir);
            // Bounded patterns: a longer shortest path is not a match.
            let want = want.filter(|(len, _)| !pattern.contains("..6") || *len <= 6);
            let anchors = format!("MATCH (a:P {{k: {a}}}), (b:P {{k: {b}}}) ");
            // One pair, the whole path read.
            let rows = same(
                w,
                &format!("{anchors}MATCH p = shortestPath((a){pattern}(b)) RETURN p"),
            )
            .await;
            assert_eq!(
                rows.first().and_then(|r| path_len(r, "p")),
                want.map(|(len, _)| len),
                "{a}->{b} {pattern}"
            );
            // Only whether it matched and its length (the topology from the
            // start).
            let rows = same(
                w,
                &format!(
                    "{anchors}OPTIONAL MATCH p = shortestPath((a){pattern}(b)) \
                     RETURN CASE p IS NULL WHEN true THEN -1 ELSE length(p) END AS d"
                ),
            )
            .await;
            assert_eq!(
                int(&rows[0], "d"),
                want.map_or(-1, |(len, _)| len as i64),
                "{a}->{b} {pattern} length"
            );
            // Every shortest path, with relationship values.
            let rows = same(
                w,
                &format!(
                    "{anchors}MATCH p = allShortestPaths((a){pattern}(b)) \
                     RETURN p, [r IN relationships(p) | r.w] AS ws"
                ),
            )
            .await;
            assert_eq!(
                rows.len() as u64,
                want.map_or(0, |(_, ways)| ways),
                "{a}->{b} {pattern} all"
            );
            for row in &rows {
                assert_eq!(path_len(row, "p"), want.map(|(len, _)| len));
            }
        }
        // A lower bound of two or more, the relationship list bound.
        same(
            w,
            &format!(
                "MATCH (a:P {{k: {a}}}), (b:P {{k: {b}}}) \
                 MATCH p = shortestPath((a)-[rs:R|S*2..4]-(b)) \
                 RETURN p, [r IN rs | r.w] AS ws"
            ),
        )
        .await;
        same(
            w,
            &format!(
                "MATCH (a:P {{k: {a}}}), (b:P {{k: {b}}}) \
                 MATCH p = allShortestPaths((a)-[:R*2..3]->(b)) RETURN p"
            ),
        )
        .await;
        // Many targets from one source, bounded.
        let rows = same(
            w,
            &format!(
                "MATCH (a:P {{k: {a}}}), (b:P) WHERE a <> b \
                 MATCH p = shortestPath((a)-[:R|S*1..3]-(b)) RETURN b.k AS b, p ORDER BY b"
            ),
        )
        .await;
        for row in &rows {
            let target = int(row, "b");
            let want = model
                .shortest(a, target, &["R", "S"], '-')
                .map(|(len, _)| len);
            assert_eq!(path_len(row, "p"), want, "{a}->{target} many");
        }
        let reached = (0..NODES)
            .filter(|t| *t != a)
            .filter(|t| {
                model
                    .shortest(a, *t, &["R", "S"], '-')
                    .is_some_and(|(len, _)| len <= 3)
            })
            .count();
        assert_eq!(rows.len(), reached, "{a} many: targets");
        same(
            w,
            &format!(
                "MATCH (a:P {{k: {a}}}), (b:P) WHERE a <> b \
                 MATCH p = allShortestPaths((a)-[:R*1..3]->(b)) \
                 RETURN b.k AS b, p, relationships(p) AS rs"
            ),
        )
        .await;
        // Zero length: the source is its own target.
        let rows = same(
            w,
            &format!(
                "MATCH (a:P {{k: {a}}}), (b:P {{k: {a}}}) \
                 MATCH p = shortestPath((a)-[:R*0..]-(b)) RETURN p"
            ),
        )
        .await;
        assert_eq!(rows.first().and_then(|r| path_len(r, "p")), Some(0));
    }
    assert!(
        shortest_topology::searches() > searches,
        "the topology search must have run"
    );
    assert_eq!(
        shortest_topology::fallbacks(),
        fallbacks,
        "no fallback expected"
    );
}

#[tokio::test]
async fn shortest_paths_over_topology_answer_as_before() {
    let _one = ONE_AT_A_TIME.lock().await;
    for seed in [3u64, 77, 2024, 90_001] {
        let mut w = open(&format!("sp-topo-{seed}")).await;
        let mut model = Model::default();
        let mut rng = Rng(seed);
        write(
            &mut w,
            &format!("UNWIND range(0, {}) AS k CREATE (:P {{k: k}})", NODES - 1),
        )
        .await;
        // Memtable only.
        add_rels(&mut w, &mut model, &mut rng, 30).await;
        check(&w, &model, &mut rng).await;
        // Flushed, more on top, some deleted.
        flush(&mut w).await;
        add_rels(&mut w, &mut model, &mut rng, 20).await;
        delete_some(&mut w, &mut model, &mut rng).await;
        check(&w, &model, &mut rng).await;
        // Two flushes compacted, then an unflushed batch with deletes.
        flush(&mut w).await;
        compact(&mut w).await;
        add_rels(&mut w, &mut model, &mut rng, 12).await;
        delete_some(&mut w, &mut model, &mut rng).await;
        check(&w, &model, &mut rng).await;
    }
}

#[tokio::test]
async fn only_the_returned_relationships_are_read_whole() {
    let _one = ONE_AT_A_TIME.lock().await;
    let mut w = open("sp-topo-chain").await;
    // A chain 0 - 1 - ... - 9 plus a long detour: the path has 9
    // relationships; the search reaches every one of the 20.
    write(&mut w, "UNWIND range(0, 19) AS k CREATE (:P {k: k})").await;
    write(
        &mut w,
        "UNWIND range(0, 8) AS k MATCH (a:P {k: k}), (b:P {k: k + 1}) \
         CREATE (a)-[:R {w: k}]->(b)",
    )
    .await;
    write(
        &mut w,
        "UNWIND range(10, 18) AS k MATCH (a:P {k: k}), (b:P {k: k + 1}) \
         CREATE (a)-[:R {w: k}]->(b)",
    )
    .await;
    write(
        &mut w,
        "MATCH (a:P {k: 0}), (b:P {k: 10}), (c:P {k: 19}), (d:P {k: 9}) \
         CREATE (a)-[:R {w: 100}]->(b), (c)-[:R {w: 101}]->(d)",
    )
    .await;
    flush(&mut w).await;
    let query = "MATCH (a:P {k: 0}), (b:P {k: 9}) \
                 MATCH p = shortestPath((a)-[:R*]->(b)) RETURN [r IN relationships(p) | r.w] AS ws";
    let fetched = shortest_topology::fetched();
    let rows = same(&w, query).await;
    assert_eq!(
        format!("{:?}", rows[0].get("ws")),
        format!(
            "{:?}",
            Some(RuntimeValue::List(
                (0..9).map(RuntimeValue::Integer).collect()
            ))
        )
    );
    assert_eq!(shortest_topology::fetched() - fetched, 9);
}

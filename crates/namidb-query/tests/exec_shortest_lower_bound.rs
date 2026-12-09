//! `shortestPath` and `allShortestPaths` with a lower bound of 2 or more are
//! exact (3.7).
//!
//! The search keeps a few walks per `(node, hop)` and used to keep exactly
//! one, which a relationship already on that walk could block where another
//! walk was free: `-[*2..4]-` between adjacent nodes could return a longer
//! path than the shortest, or none. On small generated graphs (cycles,
//! parallel relationships, self-loops, adjacent endpoints, both directions)
//! every pair is compared with an exhaustive oracle: the variable-length
//! pattern over the same range, whose shortest trails are the answer.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use namidb_core::id::NamespaceId;
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::walker::lower_bound;
use namidb_query::{
    execute, execute_with_limits, execute_write, lower, optimize, parse, ExecError, Params,
    RuntimeValue,
};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;

fn parallel_edges_on() {
    static ON: std::sync::Once = std::sync::Once::new();
    ON.call_once(|| std::env::set_var("NAMIDB_PARALLEL_EDGES", "1"));
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// `(src, dst, e)` relationships of a random small graph: a few cycles, a
/// parallel relationship, a self-loop and some pendant nodes.
fn graph(seed: u64) -> (usize, Vec<(usize, usize, usize)>) {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03);
    let nodes = 4 + rng.below(6) as usize;
    let mut edges = Vec::new();
    let count = nodes + rng.below(nodes as u64 + 3) as usize;
    for _ in 0..count {
        let a = rng.below(nodes as u64) as usize;
        let b = rng.below(nodes as u64) as usize;
        edges.push((a, b));
    }
    if rng.below(2) == 0 {
        let (a, b) = edges[0];
        edges.push((a, b));
    }
    if rng.below(3) == 0 {
        let a = rng.below(nodes as u64) as usize;
        edges.push((a, a));
    }
    let edges = edges
        .into_iter()
        .enumerate()
        .map(|(e, (a, b))| (a, b, e))
        .collect();
    (nodes, edges)
}

async fn store(seed: u64, nodes: usize, edges: &[(usize, usize, usize)]) -> WriterSession {
    parallel_edges_on();
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("shortest-lower-{seed}")).unwrap(),
    );
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let ks: Vec<String> = (0..nodes).map(|k| k.to_string()).collect();
    let create = format!("UNWIND [{}] AS k CREATE (:P {{k: k}})", ks.join(", "));
    write(&mut writer, &create).await;
    if !edges.is_empty() {
        let list: Vec<String> = edges
            .iter()
            .map(|(a, b, e)| format!("[{a}, {b}, {e}]"))
            .collect();
        let create = format!(
            "UNWIND [{}] AS t MATCH (a:P {{k: t[0]}}), (b:P {{k: t[1]}}) \
             CREATE (a)-[:R {{e: t[2]}}]->(b)",
            list.join(", ")
        );
        write(&mut writer, &create).await;
    }
    writer
}

async fn write(writer: &mut WriterSession, text: &str) {
    let plan = lower(&parse(text).unwrap()).unwrap();
    execute_write(&plan, writer, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    writer.commit_batch().await.unwrap();
}

fn int(v: &RuntimeValue) -> i64 {
    match v {
        RuntimeValue::Integer(n) => *n,
        other => panic!("not an integer: {other:?}"),
    }
}

fn ints(v: &RuntimeValue) -> Vec<i64> {
    match v {
        RuntimeValue::List(items) => items.iter().map(int).collect(),
        other => panic!("not a list: {other:?}"),
    }
}

/// `(a, b) -> [(nodes, rels)]` of `query`, which returns `a`, `b`, `ns`
/// and `rs` per row.
async fn paths(writer: &WriterSession, query: &str) -> Paths {
    let snap = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    let rows = execute(&plan, &snap, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{query}: {e}"));
    let mut out: Paths = BTreeMap::new();
    for row in rows {
        let a = int(row.get("a").unwrap());
        let b = int(row.get("b").unwrap());
        let ns = ints(row.get("ns").unwrap());
        let rs = ints(row.get("rs").unwrap());
        out.entry((a, b)).or_default().push((ns, rs));
    }
    for found in out.values_mut() {
        found.sort();
    }
    out
}

/// The shortest trails of every pair by the exhaustive pattern.
fn shortest_only(all: Paths) -> Paths {
    all.into_iter()
        .map(|(pair, found)| {
            let best = found.iter().map(|(_, rs)| rs.len()).min().unwrap();
            let kept = found
                .into_iter()
                .filter(|(_, rs)| rs.len() == best)
                .collect();
            (pair, kept)
        })
        .collect()
}

fn is_trail(
    edges: &[(usize, usize, usize)],
    directed: bool,
    (a, b): (i64, i64),
    (ns, rs): &(Vec<i64>, Vec<i64>),
) -> bool {
    if ns.len() != rs.len() + 1 || ns[0] != a || *ns.last().unwrap() != b {
        return false;
    }
    let distinct: BTreeSet<i64> = rs.iter().copied().collect();
    if distinct.len() != rs.len() {
        return false;
    }
    rs.iter().enumerate().all(|(i, e)| {
        let (s, d, _) = edges[*e as usize];
        let (s, d) = (s as i64, d as i64);
        (s == ns[i] && d == ns[i + 1]) || (!directed && d == ns[i] && s == ns[i + 1])
    })
}

/// `(a, b)` -> the `(nodes, relationships)` of each path between them.
type Paths = BTreeMap<(i64, i64), Vec<(Vec<i64>, Vec<i64>)>>;

const GRAPHS: u64 = 20;

/// For every generated graph, range and direction: `shortestPath` returns a
/// trail of the oracle's shortest length for exactly the pairs the oracle
/// connects, and `allShortestPaths` returns exactly the oracle's shortest
/// trails.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lower_bounds_of_two_or_more_match_the_exhaustive_search() {
    let mut searches = 0usize;
    for seed in 0..GRAPHS {
        let (nodes, edges) = graph(seed);
        let writer = store(seed, nodes, &edges).await;
        for (min, max) in [(2, 3), (3, 5), (2, 0), (4, 0)] {
            // `0`: no upper bound. A trail is at most every relationship long.
            if max == 0 && edges.len() > 10 {
                // The exhaustive oracle enumerates every trail: keep it small.
                continue;
            }
            let range = if max == 0 {
                format!("{min}..")
            } else {
                format!("{min}..{max}")
            };
            let oracle_range = if max == 0 {
                format!("{min}..{}", edges.len().max(min))
            } else {
                range.clone()
            };
            for (left, right, directed) in [("-", "-", false), ("-", "->", true)] {
                let tail = "RETURN a.k AS a, b.k AS b, [n IN nodes(p) | n.k] AS ns, \
                            [r IN relationships(p) | r.e] AS rs";
                let oracle = shortest_only(
                    paths(
                        &writer,
                        &format!(
                            "MATCH (a:P), (b:P) MATCH p = (a){left}[:R*{oracle_range}]{right}(b) \
                             {tail}"
                        ),
                    )
                    .await,
                );
                let first = paths(
                    &writer,
                    &format!(
                        "MATCH (a:P), (b:P) \
                         MATCH p = shortestPath((a){left}[:R*{range}]{right}(b)) {tail}"
                    ),
                )
                .await;
                let all = paths(
                    &writer,
                    &format!(
                        "MATCH (a:P), (b:P) \
                         MATCH p = allShortestPaths((a){left}[:R*{range}]{right}(b)) {tail}"
                    ),
                )
                .await;
                let context = format!("seed {seed} *{range} directed={directed} {edges:?}");
                let extra: Vec<_> = first
                    .iter()
                    .filter(|(p, _)| !oracle.contains_key(p))
                    .collect();
                let missing: Vec<_> = oracle
                    .iter()
                    .filter(|(p, _)| !first.contains_key(p))
                    .collect();
                assert!(
                    extra.is_empty() && missing.is_empty(),
                    "shortestPath pairs, {context}\nextra {extra:?}\nmissing {missing:?}"
                );
                for (pair, found) in &first {
                    assert_eq!(found.len(), 1, "{pair:?} {context}");
                    let path = &found[0];
                    assert!(
                        is_trail(&edges, directed, *pair, path),
                        "{pair:?} {path:?} {context}"
                    );
                    assert_eq!(
                        path.1.len(),
                        oracle[pair][0].1.len(),
                        "shortestPath length {pair:?} {context}"
                    );
                    assert!(oracle[pair].contains(path), "{pair:?} {context}");
                }
                assert_eq!(all, oracle, "allShortestPaths, {context}");
                searches += oracle.len();
            }
        }
    }
    eprintln!(
        "{searches} connected pairs; repeated searches: {} keeping more walks, {} keeping every walk",
        lower_bound::lossy_repeats(),
        lower_bound::exhaustive_repeats()
    );
    assert!(searches > 300, "only {searches} connected pairs");
}

/// The 3.6 search (the switch off) returned a longer path, or none, for some
/// of these pairs: the differential above would catch the old behaviour.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_old_search_misses_shortest_paths_the_oracle_finds() {
    let mut differ = 0usize;
    for seed in 0..GRAPHS {
        let (nodes, edges) = graph(seed);
        let writer = store(seed + 10_000, nodes, &edges).await;
        let tail = "RETURN a.k AS a, b.k AS b, [n IN nodes(p) | n.k] AS ns, \
                    [r IN relationships(p) | r.e] AS rs";
        let oracle = shortest_only(
            paths(
                &writer,
                &format!("MATCH (a:P), (b:P) MATCH p = (a)-[:R*2..5]-(b) {tail}"),
            )
            .await,
        );
        lower_bound::set_switch_for_tests(Some(false));
        let old = paths(
            &writer,
            &format!("MATCH (a:P), (b:P) MATCH p = shortestPath((a)-[:R*2..5]-(b)) {tail}"),
        )
        .await;
        lower_bound::set_switch_for_tests(None);
        for (pair, want) in &oracle {
            match old.get(pair) {
                Some(found) if found[0].1.len() == want[0].1.len() => {}
                _ => differ += 1,
            }
        }
    }
    assert!(differ > 0, "the generated graphs never trip the old search");
}

/// `allShortestPaths` with a lower bound and no upper bound toward a target
/// it cannot reach used to enumerate every trail of a dense component up to
/// the 64-hop cap (past any query timeout); it now answers no row at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unreachable_target_without_an_upper_bound_answers_at_once() {
    // A complete graph on 7 nodes (21 relationships) and one isolated node.
    let mut edges = Vec::new();
    for a in 0..7 {
        for b in a + 1..7 {
            edges.push((a, b, edges.len()));
        }
    }
    let writer = store(99_999, 8, &edges).await;
    let snap = writer.snapshot();
    for function in ["allShortestPaths", "shortestPath"] {
        let query = format!(
            "MATCH (a:P {{k: 0}}), (b:P {{k: 7}}) \
             MATCH p = {function}((a)-[:R*2..]-(b)) RETURN count(*) AS c"
        );
        let plan = optimize(
            lower(&parse(&query).unwrap()).unwrap(),
            &StatsCatalog::empty(),
        );
        let start = Instant::now();
        let deadline = start + Duration::from_secs(20);
        let rows = execute_with_limits(&plan, &snap, &Params::new(), Some(deadline), None)
            .await
            .unwrap_or_else(|e: ExecError| panic!("{query}: {e}"));
        assert_eq!(int(rows[0].get("c").unwrap()), 0, "{query}");
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "{query}: {:?}",
            start.elapsed()
        );
        // Within the component every pair has a shortest path of length 2.
        let query = format!(
            "MATCH (a:P {{k: 0}}), (b:P {{k: 1}}) \
             MATCH p = {function}((a)-[:R*2..]-(b)) RETURN count(*) AS c"
        );
        let plan = optimize(
            lower(&parse(&query).unwrap()).unwrap(),
            &StatsCatalog::empty(),
        );
        let rows = execute_with_limits(&plan, &snap, &Params::new(), Some(deadline), None)
            .await
            .unwrap();
        let want = if function == "shortestPath" { 1 } else { 5 };
        assert_eq!(int(rows[0].get("c").unwrap()), want, "{query}");
    }
}

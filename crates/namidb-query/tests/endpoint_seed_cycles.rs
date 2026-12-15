//! rQ46-1 (already in 3.7.0): `MATCH (a)-[:K*1..n]-(f) RETURN DISTINCT f`
//! answered by the endpoint BFS left out the seed `a` when it lies on a
//! cycle of three or more relationships within the range: the BFS's
//! visited set pruned the walk back to the seed. Under trail semantics
//! (openCypher relationship uniqueness) a-b-c-a is a valid path, so `a` is
//! one of its own endpoints. Each answer is compared with the plain path
//! enumeration (a second DISTINCT column that reads the seed keeps the BFS
//! out), with the 3.8 shape switches on and off.

// Tests serialise on a process-wide std mutex (they share the switches).
#![allow(clippy::await_holding_lock)]

use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::NamespaceId;
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::traversal_shapes::{
    set_bfs_filters_for_tests, set_chain_for_tests, thread_route_count, thread_seed_cycle_count,
    EndpointRoute,
};
use namidb_query::{
    execute_with_limits, execute_write, lower, optimize, parse, Params, Row, RuntimeValue,
};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct Switches;

impl Switches {
    fn set(on: bool) -> Self {
        set_bfs_filters_for_tests(Some(on));
        set_chain_for_tests(Some(on));
        Switches
    }
}

impl Drop for Switches {
    fn drop(&mut self) {
        set_bfs_filters_for_tests(None);
        set_chain_for_tests(None);
    }
}

async fn store(name: &str) -> WriterSession {
    WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap()
}

async fn write(w: &mut WriterSession, text: &str, params: &Params) {
    let plan = lower(&parse(text).unwrap()).unwrap();
    execute_write(&plan, w, params)
        .await
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    w.commit_batch().await.unwrap();
}

/// Nodes `:P {mid: 0..n}` (every third also `:Q`) and one `K` relationship
/// per pair in `pairs` (self-loops and parallel copies allowed).
async fn graph(name: &str, n: i64, pairs: &[(i64, i64)]) -> WriterSession {
    let mut w = store(name).await;
    let mut p = Params::new();
    p.insert(
        "n".into(),
        RuntimeValue::List((0..n).map(RuntimeValue::Integer).collect()),
    );
    write(&mut w, "UNWIND $n AS i CREATE (:P {mid: i})", &p).await;
    write(
        &mut w,
        "MATCH (p:P) WHERE p.mid % 3 = 2 SET p:Q",
        &Params::new(),
    )
    .await;
    let mut p = Params::new();
    p.insert(
        "e".into(),
        RuntimeValue::List(
            pairs
                .iter()
                .map(|(a, b)| {
                    RuntimeValue::List(vec![RuntimeValue::Integer(*a), RuntimeValue::Integer(*b)])
                })
                .collect(),
        ),
    );
    write(
        &mut w,
        "UNWIND $e AS e MATCH (a:P {mid: e[0]}), (b:P {mid: e[1]}) CREATE (a)-[:K]->(b)",
        &p,
    )
    .await;
    w
}

fn mids(rows: &[Row]) -> Vec<i64> {
    let mut v: Vec<i64> = rows
        .iter()
        .map(|r| match r.get("m") {
            Some(RuntimeValue::Integer(i)) => *i,
            other => panic!("m: {other:?}"),
        })
        .collect();
    v.sort();
    v.dedup();
    v
}

async fn rows(w: &WriterSession, q: &str, on: bool) -> Vec<Row> {
    let _switches = Switches::set(on);
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &catalog);
    execute_with_limits(&plan, &snap, &Params::new(), None, None)
        .await
        .unwrap_or_else(|e| panic!("{q}: {e}"))
}

/// The BFS answer and the plain-path answer of `pattern` from seed `start`.
async fn both(w: &WriterSession, pattern: &str, start: i64, on: bool) -> (Vec<i64>, Vec<i64>) {
    let bfs = format!("MATCH (a:P {{mid: {start}}}){pattern} RETURN DISTINCT f.mid AS m");
    let plain = format!(
        "MATCH (a:P {{mid: {start}}}){pattern} RETURN DISTINCT f.mid AS m, a.mid - a.mid AS z"
    );
    (
        mids(&rows(w, &bfs, on).await),
        mids(&rows(w, &plain, on).await),
    )
}

fn cycle(len: i64) -> Vec<(i64, i64)> {
    // 0 -> 1 -> ... -> len-1 -> 0, and a tail len-1 -> len.
    let mut e: Vec<(i64, i64)> = (0..len).map(|i| (i, (i + 1) % len)).collect();
    e.push((len - 1, len));
    e
}

#[tokio::test]
async fn the_seed_on_a_cycle_is_its_own_endpoint_within_the_range() {
    let _serial = serial();
    for len in [3i64, 4, 5] {
        let w = graph(&format!("rq46-cyc{len}"), len + 1, &cycle(len)).await;
        for on in [false, true] {
            for max in 1..=7u32 {
                let pattern = format!("-[:K*1..{max}]-(f)");
                let before = thread_route_count(EndpointRoute::Bfs);
                let (bfs, plain) = both(&w, &pattern, 0, on).await;
                // A single hop has no multiplicity: the BFS takes `*1..2` on.
                assert_eq!(
                    thread_route_count(EndpointRoute::Bfs) > before,
                    max >= 2,
                    "the endpoint BFS answered {pattern}"
                );
                assert_eq!(bfs, plain, "cycle {len} {pattern} on={on}");
                // The seed is its own endpoint exactly when the cycle fits.
                assert_eq!(bfs.contains(&0), max as i64 >= len, "cycle {len} {pattern}");
            }
            // Unbounded.
            let (bfs, plain) = both(&w, "-[:K*]-(f)", 0, on).await;
            assert_eq!(bfs, plain, "cycle {len} unbounded");
            assert!(bfs.contains(&0));
            // From a node off the cycle (the tail's end): the seed has one
            // relationship, so it is never its own endpoint.
            let (bfs, plain) = both(&w, "-[:K*1..7]-(f)", len, on).await;
            assert_eq!(bfs, plain);
            assert!(!bfs.contains(&len));
            // Directed: unchanged, and already correct.
            let (bfs, plain) = both(&w, "-[:K*1..7]->(f)", 0, on).await;
            assert_eq!(bfs, plain);
            assert!(bfs.contains(&0));
        }
    }
}

#[tokio::test]
async fn the_triangle_of_the_review() {
    let _serial = serial();
    let w = graph("rq46-tri", 3, &[(0, 1), (1, 2), (2, 0)]).await;
    for on in [false, true] {
        let before = thread_seed_cycle_count();
        for q in [
            "MATCH (a:P {mid: 0})-[:K*1..3]-(f) RETURN DISTINCT f.mid AS m",
            "MATCH (a:P {mid: 0})-[:K*]-(f) RETURN DISTINCT f.mid AS m",
            "MATCH (a:P {mid: 0})-[:K*1..3]-(f) WITH f.mid AS m RETURN DISTINCT m",
        ] {
            assert_eq!(mids(&rows(&w, q, on).await), vec![0, 1, 2], "{q} on={on}");
        }
        assert!(
            thread_seed_cycle_count() > before,
            "the seed check answered"
        );
    }
}

#[tokio::test]
async fn a_target_label_the_seed_lacks_keeps_it_out() {
    let _serial = serial();
    // mid 2 is :Q; seed 0 is not.
    let w = graph("rq46-lbl", 3, &[(0, 1), (1, 2), (2, 0)]).await;
    for on in [false, true] {
        let r = rows(
            &w,
            "MATCH (a:P {mid: 0})-[:K*1..3]-(f:Q) RETURN DISTINCT f.mid AS m",
            on,
        )
        .await;
        assert_eq!(mids(&r), vec![2]);
        // Seed 2 carries :Q and lies on the triangle.
        let r = rows(
            &w,
            "MATCH (a:P {mid: 2})-[:K*1..3]-(f:Q) RETURN DISTINCT f.mid AS m",
            on,
        )
        .await;
        assert_eq!(mids(&r), vec![2]);
    }
}

#[tokio::test]
async fn a_pushed_limit_still_gets_a_prefix_of_the_whole_answer() {
    let _serial = serial();
    let w = graph("rq46-lim", 6, &cycle(5)).await;
    for on in [false, true] {
        let all: Vec<String> = rows(
            &w,
            "MATCH (a:P)-[:K*1..5]-(f) RETURN DISTINCT f.mid AS m",
            on,
        )
        .await
        .iter()
        .map(|r| format!("{:?}", r.bindings))
        .collect();
        assert_eq!(all.len(), 6, "{all:?}");
        for limit in 1..=6 {
            let capped: Vec<String> = rows(
                &w,
                &format!("MATCH (a:P)-[:K*1..5]-(f) RETURN DISTINCT f.mid AS m LIMIT {limit}"),
                on,
            )
            .await
            .iter()
            .map(|r| format!("{:?}", r.bindings))
            .collect();
            assert_eq!(capped, all[..limit].to_vec(), "LIMIT {limit} on={on}");
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

#[tokio::test]
async fn random_graphs_answer_as_the_plain_paths() {
    let _serial = serial();
    for seed in 1..=6u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let n = 9 + rng.below(4) as i64;
        let m = n + rng.below(n as u64) as i64;
        let pairs: Vec<(i64, i64)> = (0..m)
            .map(|_| (rng.below(n as u64) as i64, rng.below(n as u64) as i64))
            .collect();
        let w = graph(&format!("rq46-rnd{seed}"), n, &pairs).await;
        for start in 0..n {
            for pattern in [
                "-[:K*1..3]-(f)",
                "-[:K*1..4]-(f)",
                "-[:K*..5]-(f)",
                "-[:K*0..4]-(f)",
                "-[:K*1..4]-(f:Q)",
            ] {
                let (bfs, plain) = both(&w, pattern, start, seed % 2 == 0).await;
                assert_eq!(bfs, plain, "graph {seed} {pairs:?} start {start} {pattern}");
            }
        }
    }
}

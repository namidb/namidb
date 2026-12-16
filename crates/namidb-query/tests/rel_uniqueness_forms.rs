//! Relationship uniqueness is planned in a form linear in the pattern (one
//! shared chain of the relationships a MATCH clause bound so far, see
//! `namidb_query::plan::unique_rels`). It must keep exactly the
//! relationships the pairwise form kept (one explicit list of earlier names
//! per hop): on random patterns over random small graphs, both forms give
//! the same per-hop lists, the same errors and the same answers on the
//! flat and factorized executors, lowered and optimised (with statistics,
//! so the passes that reorder hops get their chance).
//!
//! The patterns mix named and anonymous relationships, repeated
//! relationship and node variables, undirected and variable-length steps,
//! several parts in one MATCH, separate MATCH clauses, OPTIONAL MATCH,
//! a relationship bound by an earlier clause, and pattern predicates.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::plan::set_pairwise_unique_rels_for_tests;
use namidb_query::{
    execute_factor_path, execute_flat_path, lower, optimize, parse, LogicalPlan, Params,
    RuntimeValue, StatsCatalog,
};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

/// A small deterministic generator (no external seed state).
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
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

async fn random_graph(name: &str, rng: &mut Rng) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let nodes = 3 + rng.below(4) as usize;
    let ids: Vec<NodeId> = (0..nodes).map(|_| NodeId::new()).collect();
    for (i, id) in ids.iter().enumerate() {
        let mut props: BTreeMap<String, CoreValue> = BTreeMap::new();
        props.insert("n".into(), CoreValue::I64(i as i64));
        writer
            .upsert_node(
                "P",
                *id,
                &NodeWriteRecord {
                    properties: props,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    let edges = 4 + rng.below(7);
    for _ in 0..edges {
        let s = rng.below(nodes as u64) as usize;
        // A self-loop now and then.
        let d = if rng.chance(10) {
            s
        } else {
            rng.below(nodes as u64) as usize
        };
        let t = if rng.chance(60) { "K" } else { "L" };
        writer
            .upsert_edge(
                t,
                ids[s],
                ids[d],
                &EdgeWriteRecord {
                    properties: BTreeMap::new(),
                    schema_version: 1,
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    if rng.chance(50) {
        let schema = namidb_core::schema::SchemaBuilder::new().build();
        writer.flush(schema).await.unwrap();
    }
    writer
}

/// Names handed out so far in one statement.
#[derive(Default)]
struct Names {
    nodes: Vec<String>,
    rels: Vec<String>,
    next: usize,
}

impl Names {
    fn fresh(&mut self, prefix: &str) -> String {
        self.next += 1;
        format!("{prefix}{}", self.next)
    }
}

fn node(rng: &mut Rng, names: &mut Names) -> String {
    if !names.nodes.is_empty() && rng.chance(25) {
        let i = rng.below(names.nodes.len() as u64) as usize;
        return format!("({})", names.nodes[i]);
    }
    if rng.chance(30) {
        return "()".into();
    }
    let n = names.fresh("n");
    names.nodes.push(n.clone());
    let label = if rng.chance(20) { ":P" } else { "" };
    format!("({n}{label})")
}

fn rel(rng: &mut Rng, names: &mut Names) -> String {
    let types = match rng.below(5) {
        0 | 1 => "",
        2 => ":K",
        3 => ":L",
        _ => ":K|L",
    };
    let length = match rng.below(10) {
        0 => "*1..2",
        1 => "*2",
        _ => "",
    };
    let name = if !names.rels.is_empty() && rng.chance(4) {
        // A repeated relationship variable.
        let i = rng.below(names.rels.len() as u64) as usize;
        names.rels[i].clone()
    } else if rng.chance(40) {
        let r = names.fresh("r");
        names.rels.push(r.clone());
        r
    } else {
        String::new()
    };
    let body = format!("[{name}{types}{length}]");
    match rng.below(3) {
        0 => format!("-{body}->"),
        1 => format!("<-{body}-"),
        _ => format!("-{body}-"),
    }
}

fn chain(rng: &mut Rng, names: &mut Names, start: Option<&str>, steps: usize) -> String {
    let mut out = match start {
        Some(s) => format!("({s})"),
        None => node(rng, names),
    };
    for _ in 0..steps {
        out.push_str(&rel(rng, names));
        out.push_str(&node(rng, names));
    }
    out
}

fn parts(rng: &mut Rng, names: &mut Names) -> String {
    let count = 1 + rng.below(3) as usize;
    (0..count)
        .map(|_| {
            let steps = 1 + rng.below(4) as usize;
            chain(rng, names, None, steps)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn random_query(rng: &mut Rng) -> String {
    let mut names = Names::default();
    let body = match rng.below(6) {
        // One MATCH, one or more parts.
        0 | 1 => format!("MATCH {}", parts(rng, &mut names)),
        // Two MATCH clauses: they never constrain each other.
        2 => {
            let first = parts(rng, &mut names);
            let second = parts(rng, &mut names);
            format!("MATCH {first} MATCH {second}")
        }
        // OPTIONAL MATCH from a bound node.
        3 => {
            let steps = 1 + rng.below(3) as usize;
            let opt = chain(rng, &mut names, Some("a"), steps);
            format!("MATCH (a:P) OPTIONAL MATCH {opt}")
        }
        // A relationship bound by an earlier clause, used again.
        4 => {
            let steps = 1 + rng.below(3) as usize;
            let later = chain(rng, &mut names, None, steps);
            format!("MATCH ()-[q]->() WITH q MATCH {later}, ()-[q]->()")
        }
        // A pattern predicate in the WHERE.
        _ => {
            let first = parts(rng, &mut names);
            let anchor = names.nodes.first().cloned().unwrap_or_else(|| "x".into());
            let pred = chain(rng, &mut Names::default(), Some(&anchor), 2);
            if names.nodes.is_empty() {
                format!("MATCH {first}, (x) WHERE {pred}")
            } else {
                format!("MATCH {first} WHERE {pred}")
            }
        }
    };
    format!("{body} RETURN count(*) AS c")
}

/// Each Expand's uniqueness list, as a sorted set of names, in plan order.
fn unique_lists(plan: &LogicalPlan) -> Vec<(Option<String>, Vec<String>)> {
    fn walk(plan: &LogicalPlan, out: &mut Vec<(Option<String>, Vec<String>)>) {
        if let LogicalPlan::Expand {
            rel_alias,
            unique_rels,
            ..
        } = plan
        {
            let mut names = unique_rels.to_vec();
            names.sort();
            assert_eq!(names.len(), unique_rels.len());
            out.push((rel_alias.clone(), names));
        }
        for child in plan.children() {
            walk(child, out);
        }
    }
    let mut out = Vec::new();
    walk(plan, &mut out);
    out
}

#[derive(Debug, PartialEq)]
struct Outcome {
    lowered_lists: Vec<(Option<String>, Vec<String>)>,
    optimized_lists: Vec<(Option<String>, Vec<String>)>,
    answers: Vec<Result<i64, String>>,
}

async fn run(writer: &WriterSession, query: &str, pairwise: bool) -> Result<Outcome, String> {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let parsed = parse(query).map_err(|e| format!("parse: {e:?}"))?;
    set_pairwise_unique_rels_for_tests(pairwise);
    let lowered = lower(&parsed);
    let optimized = lowered.clone().map(|plan| optimize(plan, &catalog));
    set_pairwise_unique_rels_for_tests(false);
    let lowered = lowered.map_err(|e| format!("lower: {e}"))?;
    let optimized = optimized.unwrap();
    let mut answers = Vec::new();
    for plan in [&lowered, &optimized] {
        for factor in [false, true] {
            let rows = if factor {
                execute_factor_path(plan, &snapshot, &Params::new()).await
            } else {
                execute_flat_path(plan, &snapshot, &Params::new()).await
            };
            answers.push(rows.map_err(|e| e.to_string()).map(|rows| {
                assert_eq!(rows.len(), 1, "{query}");
                match rows[0].get("c") {
                    Some(RuntimeValue::Integer(n)) => *n,
                    other => panic!("{query}: count was {other:?}"),
                }
            }));
        }
    }
    Ok(Outcome {
        lowered_lists: unique_lists(&lowered),
        optimized_lists: unique_lists(&optimized),
        answers,
    })
}

#[tokio::test]
async fn random_patterns_answer_the_same_in_both_forms() {
    let mut rng = Rng(0x5eed_2026);
    let mut planned = 0;
    let mut compared_answers = 0;
    for g in 0..12 {
        let writer = random_graph(&format!("forms-{g}"), &mut rng).await;
        for _ in 0..60 {
            let query = random_query(&mut rng);
            let chain = run(&writer, &query, false).await;
            let pairwise = run(&writer, &query, true).await;
            assert_eq!(chain, pairwise, "{query}");
            if let Ok(outcome) = &chain {
                planned += 1;
                compared_answers += outcome.answers.iter().filter(|a| a.is_ok()).count();
            }
        }
    }
    // The generator must mostly produce statements that plan and run.
    assert!(planned >= 400, "only {planned} of 720 statements planned");
    assert!(compared_answers >= 1_400, "{compared_answers}");
}

#[test]
fn long_patterns_keep_the_same_lists_in_both_forms() {
    // Mixed types, some anonymous: the chain form must list per hop exactly
    // what the pairwise form lists.
    let mut q = String::from("MATCH (a0)");
    for i in 1..=300 {
        let types = ["", ":K", ":L", ":K|L"][i % 4];
        let name = if i.is_multiple_of(3) {
            format!("r{i}")
        } else {
            String::new()
        };
        q.push_str(&format!("-[{name}{types}]->(a{i})"));
    }
    q.push_str(", (a0)-[:L]-(z) RETURN count(*) AS c");
    let parsed = parse(&q).unwrap();
    let chain = lower(&parsed).unwrap();
    set_pairwise_unique_rels_for_tests(true);
    let pairwise = lower(&parsed).unwrap();
    set_pairwise_unique_rels_for_tests(false);
    assert_eq!(unique_lists(&chain), unique_lists(&pairwise));
    assert_eq!(chain, pairwise);
    // The last hop (`(a0)-[:L]-(z)`) differs from every :L, :K|L and
    // untyped relationship before it.
    let lists = unique_lists(&chain);
    let expected = (1..=300).filter(|i| i % 4 != 1).count();
    assert_eq!(lists[0].1.len(), expected);
}

/// A directed ring of `nodes` K edges: from every node there is exactly one
/// walk of each length below `nodes`, and it never repeats an edge.
async fn ring(name: &str, nodes: usize) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let ids: Vec<NodeId> = (0..nodes).map(|_| NodeId::new()).collect();
    for id in &ids {
        writer
            .upsert_node(
                "P",
                *id,
                &NodeWriteRecord {
                    properties: BTreeMap::new(),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    for i in 0..nodes {
        writer
            .upsert_edge(
                "K",
                ids[i],
                ids[(i + 1) % nodes],
                &EdgeWriteRecord {
                    properties: BTreeMap::new(),
                    schema_version: 1,
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer
}

#[test]
fn a_long_chain_runs_the_same_in_both_forms() {
    // 150 steps around a ring of 160: one walk from each node. Undirected,
    // a walk may turn back only over a different edge, so it is the same
    // two walks (one each way) per node. Runs on the server's statement
    // stack: the plan is 150 levels deep.
    std::thread::Builder::new()
        .stack_size(namidb_query::STATEMENT_THREAD_STACK_BYTES)
        .spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async {
                let writer = ring("forms-ring", 160).await;
                for (arrow, expected) in [("-->", 160), ("--", 320)] {
                    let mut q = String::from("MATCH (a0:P)");
                    for i in 1..=150 {
                        q.push_str(&format!("{arrow}(a{i})"));
                    }
                    q.push_str(" RETURN count(*) AS c");
                    let chain = run(&writer, &q, false).await.unwrap();
                    let pairwise = run(&writer, &q, true).await.unwrap();
                    assert_eq!(chain, pairwise);
                    assert!(
                        chain.answers.iter().all(|a| *a == Ok(expected)),
                        "{arrow}: {:?}",
                        chain.answers
                    );
                }
            });
        })
        .unwrap()
        .join()
        .unwrap();
}

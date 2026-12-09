//! 3.7 meter carry: an operator's growth meter hands its count of the rows
//! it built to the operator boundary, an expansion window keeps the count it
//! made of its rows, a consuming projection sizes its input a stride at a
//! time, a streamed pipeline projects each row in place, and a streamed
//! aggregate finds a known group without allocating.
//!
//! None of it may change a number: with `NAMIDB_METER_CARRY` on and off the
//! rows are identical, the budget's peak is identical, and a budget one byte
//! under that peak refuses the statement either way while the peak itself
//! admits it. (Debug builds also assert at every boundary that a handed
//! tally equals the estimate it replaces.)

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

use namidb_query::exec::memory::{meter_tallies_used, set_meter_carry_for_tests};
use namidb_query::{
    execute_with_limits, lower, parse, with_query_memory, ExecError, Params, QueryMemoryBudget,
    QueryMemoryScope, Row,
};

async fn seed() -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new("meter-carry").unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let people: Vec<NodeId> = (0..60).map(|_| NodeId::new()).collect();
    for (i, id) in people.iter().enumerate() {
        let mut p = BTreeMap::new();
        p.insert("name".into(), CoreValue::Str(format!("person-{i}")));
        p.insert("age".into(), CoreValue::I64((i % 37) as i64));
        p.insert("bio".into(), CoreValue::Str("b".repeat(40 + i % 50)));
        writer
            .upsert_node(
                "Person",
                *id,
                &NodeWriteRecord {
                    properties: p,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    for (i, a) in people.iter().enumerate() {
        for step in [1usize, 2, 3, 7, 11] {
            let b = people[(i + step) % people.len()];
            writer
                .upsert_edge("KNOWS", *a, b, &EdgeWriteRecord::default())
                .unwrap();
        }
    }
    for m in 0..900usize {
        let id = NodeId::new();
        let mut p = BTreeMap::new();
        p.insert("length".into(), CoreValue::I64((m * 13 % 200) as i64));
        p.insert("content".into(), CoreValue::Str(format!("message {m}")));
        writer
            .upsert_node(
                "Message",
                id,
                &NodeWriteRecord {
                    properties: p,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        writer
            .upsert_edge(
                "HAS_CREATOR",
                id,
                people[m % 23],
                &EdgeWriteRecord::default(),
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer
}

async fn run(
    writer: &WriterSession,
    cypher: &str,
    budget: Option<Arc<QueryMemoryBudget>>,
) -> Result<Vec<Row>, ExecError> {
    let snap = writer.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    with_query_memory(
        budget,
        execute_with_limits(&plan, &snap, &Params::new(), None, None),
    )
    .await
}

/// Rows and budget peak of `cypher` under a large budget.
async fn measured(writer: &WriterSession, cypher: &str) -> (Vec<Row>, usize) {
    let budget = Arc::new(QueryMemoryBudget::new(1 << 40));
    let rows = run(writer, cypher, Some(Arc::clone(&budget)))
        .await
        .unwrap();
    (rows, budget.peak_bytes())
}

fn refused_by_query_budget(result: Result<Vec<Row>, ExecError>) -> bool {
    matches!(result, Err(ExecError::MemoryLimit(e)) if e.scope == QueryMemoryScope::Query)
}

const SHAPES: &[&str] = &[
    // Single-hop Expand under a consuming projection.
    "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN a.name AS a, b.name AS b, b.bio AS bio",
    // Two hops: the inner expansion's rows are settled at its boundary.
    "MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c:Person) RETURN a.name AS a, c.age AS age",
    // Variable length: the level-synchronous window keeps its count.
    "MATCH (a:Person)-[:KNOWS*1..3]->(c:Person) RETURN a.name AS a, c.name AS c",
    "MATCH (a:Person) OPTIONAL MATCH (a)-[:KNOWS*2..2]->(c:Person {age: 5}) RETURN a.name, c.name",
    // A projection that keeps its input bindings.
    "MATCH (a:Person)-[:KNOWS]->(b) WITH a, b, b.age + 1 AS next RETURN a.name, b.name, next",
    // Fused single-hop aggregate and a streamed fold over known groups.
    "MATCH (p:Person)<-[:HAS_CREATOR]-(m:Message) RETURN p.name AS p, count(m) AS n, max(m.length) AS mx ORDER BY n DESC, p",
    "MATCH (m:Message) RETURN m.length % 7 AS k, count(*) AS n, sum(m.length) AS s, collect(DISTINCT m.length % 3) AS c ORDER BY k",
    // Streamed pipeline: per-row projection between two expansions.
    "MATCH (a:Person)-[:KNOWS]->(b:Person) WITH a, b, b.age AS ba MATCH (b)-[:KNOWS]->(c:Person) WHERE c.age > ba RETURN a.name AS a, count(c) AS n ORDER BY a",
    "MATCH (a:Person)-[:KNOWS]->(b:Person) WITH b.name AS bn, b MATCH (b)<-[:HAS_CREATOR]-(m) RETURN bn, sum(m.length) AS s ORDER BY bn",
    // Streamed pipeline whose per-row projection builds rows over the
    // meter's flush size: each is checked against the budget on its own.
    "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.age < 3 WITH a, b, [x IN range(1, 6000) | toString(x)] AS big MATCH (b)-[:KNOWS]->(c:Person) RETURN a.name AS a, count(c) AS n, sum(size(big)) AS s ORDER BY a",
];

#[tokio::test]
async fn carried_tallies_change_no_row_and_no_byte() {
    let writer = seed().await;
    for cypher in SHAPES {
        // Warm the caches so both runs read the same way.
        set_meter_carry_for_tests(Some(false));
        let _ = measured(&writer, cypher).await;
        let (rows_off, peak_off) = measured(&writer, cypher).await;
        set_meter_carry_for_tests(Some(true));
        let (rows_on, peak_on) = measured(&writer, cypher).await;
        let unscoped = run(&writer, cypher, None).await.unwrap();
        set_meter_carry_for_tests(None);
        assert_eq!(rows_on, rows_off, "rows differ for {cypher}");
        assert_eq!(rows_on, unscoped, "budget changed the rows of {cypher}");
        assert_eq!(peak_on, peak_off, "budget peak differs for {cypher}");
        assert!(!rows_on.is_empty(), "{cypher} returned nothing");
    }
}

#[tokio::test]
async fn boundaries_take_the_meter_tally() {
    let writer = seed().await;
    set_meter_carry_for_tests(Some(true));
    let before = meter_tallies_used();
    let _ = measured(&writer, SHAPES[0]).await;
    let used = meter_tallies_used() - before;
    set_meter_carry_for_tests(None);
    // The Expand and the projection above it both hand their tally over.
    assert!(used >= 2, "only {used} boundaries took a tally");
}

#[tokio::test]
async fn the_limits_refuse_exactly_what_they_refused() {
    let writer = seed().await;
    for cypher in SHAPES {
        set_meter_carry_for_tests(Some(false));
        let _ = measured(&writer, cypher).await;
        let (_, peak) = measured(&writer, cypher).await;
        for carry in [false, true] {
            set_meter_carry_for_tests(Some(carry));
            let under = run(
                &writer,
                cypher,
                Some(Arc::new(QueryMemoryBudget::new(peak - 1))),
            )
            .await;
            assert!(
                refused_by_query_budget(under),
                "carry={carry}: one byte under the peak must refuse {cypher}"
            );
            let at = run(
                &writer,
                cypher,
                Some(Arc::new(QueryMemoryBudget::new(peak))),
            )
            .await;
            assert!(
                at.is_ok(),
                "carry={carry}: the peak itself must admit {cypher}: {:?}",
                at.err()
            );
        }
        set_meter_carry_for_tests(None);
    }
}

#[tokio::test]
async fn the_row_cap_still_counts_every_operator() {
    let writer = seed().await;
    let cypher = "MATCH (a:Person)-[:KNOWS*1..3]->(c:Person) RETURN a.name AS a, c.name AS c";
    let snap = writer.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    let all = run(&writer, cypher, None).await.unwrap().len();
    for carry in [false, true] {
        set_meter_carry_for_tests(Some(carry));
        let budget = Some(Arc::new(QueryMemoryBudget::new(1 << 40)));
        let capped = with_query_memory(
            budget,
            execute_with_limits(&plan, &snap, &Params::new(), None, Some(all - 1)),
        )
        .await;
        assert!(
            matches!(capped, Err(ExecError::RowCap(cap)) if cap == all - 1),
            "carry={carry}: {:?}",
            capped.map(|rows| rows.len())
        );
    }
    set_meter_carry_for_tests(None);
}

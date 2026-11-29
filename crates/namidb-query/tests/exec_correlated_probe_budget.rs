//! QR-3 (3.6): the shared scan fallback of a correlated property lookup
//! (`ProbeMemo`) holds the looked-up property of every node of the label
//! for the whole operator. That map counts against the query's working
//! memory budget, so a label larger than the budget stops with a clean
//! `query_memory_limit` instead of growing outside it, and a budget that
//! fits returns exactly the rows of the per-row fallback.

use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::plan_routes::{self, Route};
use namidb_query::parser::ast::{Expression, ExpressionKind, Identifier};
use namidb_query::{
    execute, lower, parse, with_query_memory, ExecError, LogicalPlan, Params, QueryMemoryBudget,
};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

const NODES: usize = 30_000;
const MIB: usize = 1024 * 1024;

/// `B` nodes with an unindexed Int64 `num` (`i % 1000`), memtable only: the
/// index route declines every value and the lookup takes the scan fallback.
async fn store(name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    for i in 0..NODES {
        let record = NodeWriteRecord {
            properties: [("num".to_string(), CoreValue::I64((i % 1000) as i64))]
                .into_iter()
                .collect(),
            schema_version: 1,
            ..Default::default()
        };
        writer.upsert_node("B", NodeId::new(), &record).unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer
}

fn find_unwind(plan: &LogicalPlan) -> Option<LogicalPlan> {
    if matches!(plan, LogicalPlan::Unwind { .. }) {
        return Some(plan.clone());
    }
    plan.children().into_iter().find_map(find_unwind)
}

/// `UNWIND [3, 5, 5] AS k` feeding `NodeByPropertyValue(B.num = k)`.
fn plan() -> LogicalPlan {
    let driver = find_unwind(&lower(&parse("UNWIND [3, 5, 5] AS k RETURN k").unwrap()).unwrap())
        .expect("an Unwind");
    let LogicalPlan::Unwind { list, .. } = &driver else {
        unreachable!()
    };
    let span = list.span;
    LogicalPlan::NodeByPropertyValue {
        input: Box::new(driver),
        label: "B".into(),
        alias: "y".into(),
        property: "num".into(),
        value: Expression {
            span,
            kind: ExpressionKind::Variable(Identifier::new("k", span)),
        },
        multi: true,
    }
}

async fn run(
    writer: &WriterSession,
    budget: Option<usize>,
    off: &[Route],
) -> Result<usize, ExecError> {
    plan_routes::set_for_tests(Some(off));
    let snapshot = writer.snapshot();
    let plan = plan();
    let result = with_query_memory(
        budget.map(|b| Arc::new(QueryMemoryBudget::new(b))),
        execute(&plan, &snapshot, &Params::new()),
    )
    .await;
    plan_routes::set_for_tests(None);
    result.map(|rows| rows.len())
}

#[tokio::test]
async fn the_shared_scan_map_counts_against_the_query_budget() {
    let writer = store("qr3-probe-budget").await;
    let expected = 3 * NODES / 1000;
    // Without a budget, and with one that fits, the memo answers exactly.
    assert_eq!(run(&writer, None, &[]).await.unwrap(), expected);
    assert_eq!(run(&writer, Some(256 * MIB), &[]).await.unwrap(), expected);
    assert_eq!(
        run(&writer, None, &[Route::CorrelatedLookup])
            .await
            .unwrap(),
        expected
    );
    // A label-sized map over the budget stops cleanly.
    match run(&writer, Some(MIB / 2), &[]).await {
        Err(ExecError::MemoryLimit(_)) => {}
        other => panic!("the scan map must hit the budget, got {other:?}"),
    }
}

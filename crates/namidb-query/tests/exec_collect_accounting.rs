//! 3.6: a streamed aggregate (`collect()` and friends) is charged for what
//! it really holds. It releases each input row once folded and counts the
//! values it gathered once (as output), not once as state and again as
//! output, so a `collect()` is held to about the larger of its input and its
//! output instead of their sum plus the output again. A statement that still
//! does not fit names the operator, its rows and the knob.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::plan_routes::{self, Route};
use namidb_query::{
    execute_with_limits, lower, optimize, parse, with_query_memory, ExecError, Params,
    QueryMemoryBudget, QueryMemoryExceeded, QueryMemoryScope, Row, StatsCatalog,
};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

const MIB: usize = 1024 * 1024;
const DOCS: usize = 1500;

async fn corpus(name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let hubs: Vec<NodeId> = (0..3).map(|_| NodeId::new()).collect();
    for (h, id) in hubs.iter().enumerate() {
        writer
            .upsert_node(
                "Hub",
                *id,
                &NodeWriteRecord {
                    properties: BTreeMap::from([("name".into(), CoreValue::Str(format!("h{h}")))]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    for i in 0..DOCS {
        let id = NodeId::new();
        writer
            .upsert_node(
                "Doc",
                id,
                &NodeWriteRecord {
                    properties: BTreeMap::from([(
                        "body".into(),
                        CoreValue::Str(format!("{i:06}-{}", "x".repeat(1500))),
                    )]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        writer
            .upsert_edge(
                "HAS",
                hubs[i % hubs.len()],
                id,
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

const COLLECT: &str =
    "MATCH (h:Hub)-[:HAS]->(d:Doc) RETURN h.name AS hub, collect(d.body) AS bodies";

/// Rows and the budget's peak, with the accounting route on or off.
async fn run(
    writer: &WriterSession,
    budget: Arc<QueryMemoryBudget>,
    accounting: bool,
) -> Result<Vec<Row>, ExecError> {
    let off: &[Route] = if accounting {
        &[]
    } else {
        &[Route::AggregateAccounting]
    };
    plan_routes::set_for_tests(Some(off));
    let snapshot = writer.snapshot();
    let plan = optimize(
        lower(&parse(COLLECT).unwrap()).unwrap(),
        &StatsCatalog::empty(),
    );
    let result = with_query_memory(
        Some(budget),
        execute_with_limits(&plan, &snapshot, &Params::new(), None, None),
    )
    .await;
    plan_routes::set_for_tests(None);
    result.map(|mut rows| {
        rows.sort_by_key(|row| format!("{:?}", row.bindings.get("hub")));
        rows
    })
}

#[tokio::test]
async fn collect_is_charged_once() {
    let writer = corpus("fpl-collect-peak").await;
    // 3.8 (Q2): the routes are compared with node values charged to every
    // holder, the rule they were built against (this runtime is
    // single-threaded, so the override covers every node the statements
    // build). Charged once, the legacy route stops counting the expanded
    // nodes twice as well, and the two routes come close.
    namidb_query::exec::memory::set_node_charge_once_for_tests(Some(false));
    let new_budget = Arc::new(QueryMemoryBudget::new(256 * MIB));
    let old_budget = Arc::new(QueryMemoryBudget::new(256 * MIB));
    let new_rows = run(&writer, Arc::clone(&new_budget), true).await.unwrap();
    let old_rows = run(&writer, Arc::clone(&old_budget), false).await.unwrap();
    assert_eq!(new_rows, old_rows, "accounting must not change results");
    assert_eq!(new_rows.len(), 3);
    let (new_peak, old_peak) = (new_budget.peak_bytes(), old_budget.peak_bytes());
    // The gathered bodies alone are ~2.2 MiB.
    assert!(new_peak > 2 * MIB, "peak {new_peak}");
    assert!(
        (new_peak as f64) < 0.8 * old_peak as f64,
        "new peak {new_peak} must be well under the old {old_peak}"
    );
    // A budget between the two now fits, and did not before.
    let between = (new_peak + old_peak) / 2;
    assert!(
        run(&writer, Arc::new(QueryMemoryBudget::new(between)), true)
            .await
            .is_ok()
    );
    assert!(matches!(
        run(&writer, Arc::new(QueryMemoryBudget::new(between)), false).await,
        Err(ExecError::MemoryLimit(_))
    ));
    namidb_query::exec::memory::set_node_charge_once_for_tests(Some(true));
    for accounting in [true, false] {
        let once = Arc::new(QueryMemoryBudget::new(256 * MIB));
        let rows = run(&writer, Arc::clone(&once), accounting).await.unwrap();
        assert_eq!(rows, new_rows);
        let peak = once.peak_bytes();
        assert!(peak > 2 * MIB, "peak {peak}");
        assert!(
            (peak as f64) < 1.2 * new_peak as f64 && (peak as f64) < 0.7 * old_peak as f64,
            "charged once ({accounting}): peak {peak} against {new_peak} and {old_peak}"
        );
        assert_eq!(once.node_bytes(), 0, "every node was dropped");
    }
    namidb_query::exec::memory::set_node_charge_once_for_tests(None);
}

#[tokio::test]
async fn the_error_names_the_operator_and_the_knob() {
    let writer = corpus("fpl-collect-error").await;
    let err = run(&writer, Arc::new(QueryMemoryBudget::new(MIB)), true)
        .await
        .unwrap_err();
    let ExecError::MemoryLimit(exceeded) = &err else {
        panic!("expected a memory stop, got {err:?}");
    };
    assert!(exceeded.operator.is_some(), "{exceeded:?}");
    let text = err.to_string();
    assert!(text.contains("working-memory budget in "), "{text}");
    assert!(text.contains("NAMIDB_QUERY_MEMORY_MAX_BYTES"), "{text}");
    assert!(text.contains("MiB"), "{text}");
    // The aggregate's advice names collect().
    let aggregate = QueryMemoryExceeded {
        scope: QueryMemoryScope::Query,
        required_bytes: 3 * MIB,
        limit_bytes: MIB,
        operator: Some("Aggregate"),
        rows: Some(3),
    };
    let text = ExecError::MemoryLimit(aggregate).to_string();
    assert!(text.contains("in Aggregate"), "{text}");
    assert!(text.contains("collect()"), "{text}");
    assert!(text.contains("count(DISTINCT"), "{text}");
}

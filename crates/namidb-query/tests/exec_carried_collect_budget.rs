//! FIELD2-6 (3.6 gate 3): a `collect()` list carried by `WITH` is charged
//! once. The consuming projection credited the input rows it had dropped only
//! every few thousand rows, so a projection of a few wide rows (one hub and
//! its list) checked the output on top of the still-charged input: the list
//! counted twice and the statement needed about twice the budget of
//! `size(collect())`. Now the smallest budget the list-carrying statement
//! runs under is about that of `size(collect())`, and its rows are the same
//! with or without a budget and with the copying projection
//! (`NAMIDB_ROW_PIPELINE=legacy`). `NAMIDB_PROJECT_CREDIT=legacy` restores
//! the rc3 order.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

use namidb_query::exec::memory::set_project_credit_legacy_for_tests;
use namidb_query::exec::pipeline::set_row_pipeline_for_tests;
use namidb_query::{
    execute, execute_with_limits, lower, parse, with_query_memory, ExecError, Params,
    QueryMemoryBudget, Row, RuntimeValue,
};

const DOCS: usize = 1_500;
const BODY: usize = 8_192;

const SIZE_OF_COLLECT: &str =
    "MATCH (h:Hub)-[:HAS]->(d:Doc) RETURN h.name AS h, size(collect(d.body)) AS n";
const CARRIED_LIST: &str = "MATCH (h:Hub)-[:HAS]->(d:Doc) WITH h, collect(d.body) AS bodies \
     RETURN h.name AS h, size(bodies) AS n, size(bodies[0]) > 0 AS ok";

fn node(properties: BTreeMap<String, CoreValue>) -> NodeWriteRecord {
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

/// One hub linked to `DOCS` documents with a `BODY`-byte body each.
async fn seed(name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let hub = NodeId::new();
    writer
        .upsert_node(
            "Hub",
            hub,
            &node(BTreeMap::from([(
                "name".to_string(),
                CoreValue::Str("h1".into()),
            )])),
        )
        .unwrap();
    for i in 0..DOCS {
        let doc = NodeId::new();
        let body = format!("{i:06}-{}", "b".repeat(BODY - 7));
        writer
            .upsert_node(
                "Doc",
                doc,
                &node(BTreeMap::from([("body".to_string(), CoreValue::Str(body))])),
            )
            .unwrap();
        writer
            .upsert_edge("HAS", hub, doc, &EdgeWriteRecord::default())
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer
}

fn params() -> Params {
    let mut params = Params::new();
    params.insert("pad".to_string(), RuntimeValue::String("p".repeat(4_000)));
    params
}

async fn run(
    writer: &WriterSession,
    cypher: &str,
    limit: Option<usize>,
) -> Result<Vec<Row>, ExecError> {
    let snap = writer.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    with_query_memory(
        limit.map(|limit| Arc::new(QueryMemoryBudget::new(limit))),
        execute_with_limits(&plan, &snap, &params(), None, None),
    )
    .await
}

/// The smallest budget (to 1/256 of the starting bound) `cypher` runs under.
async fn smallest_budget(writer: &WriterSession, cypher: &str) -> usize {
    let mut fits = 256 * 1024 * 1024;
    run(writer, cypher, Some(fits))
        .await
        .unwrap_or_else(|error| panic!("{cypher} under {fits}: {error}"));
    let mut fails = 0usize;
    while fits - fails > fits / 256 {
        let middle = fails + (fits - fails) / 2;
        match run(writer, cypher, Some(middle)).await {
            Ok(_) => fits = middle,
            Err(ExecError::MemoryLimit(_)) => fails = middle,
            Err(other) => panic!("{cypher}: {other}"),
        }
    }
    fits
}

/// The list alone: each element (4 KB) is far wider than the row it comes
/// from (an integer), so the aggregation's peak (its input rows and the
/// list) is about the list, and a projection that counts the carried list
/// twice needs about twice that.
const UNWIND_SIZE: &str = "UNWIND range(1, 3000) AS i WITH 'h1' AS h, i \
     RETURN h, size(collect(toString(i) + $pad)) AS n";
const UNWIND_CARRIED: &str = "UNWIND range(1, 3000) AS i WITH 'h1' AS h, i \
     WITH h, collect(toString(i) + $pad) AS bodies RETURN h, size(bodies) AS n";

#[tokio::test(flavor = "current_thread")]
async fn a_carried_collect_list_is_charged_once() {
    let writer = seed("field2-6").await;
    let gathered = DOCS * BODY;
    let size_only = smallest_budget(&writer, SIZE_OF_COLLECT).await;
    let carried = smallest_budget(&writer, CARRIED_LIST).await;
    eprintln!(
        "gathered {gathered} B: size(collect()) needs {size_only} B, the carried list {carried} B"
    );
    // 59 MiB against 36 MiB in the field before the fix.
    assert!(
        carried <= size_only + size_only / 10,
        "the carried list needs {carried} B against {size_only} B for size(collect())"
    );
    let unwind_size = smallest_budget(&writer, UNWIND_SIZE).await;
    let unwind_carried = smallest_budget(&writer, UNWIND_CARRIED).await;
    eprintln!("unwind: size(collect()) needs {unwind_size} B, the carried list {unwind_carried} B");
    // Before the fix: about twice (the list on the input and the output).
    assert!(
        unwind_carried <= unwind_size + unwind_size / 10,
        "the carried list needs {unwind_carried} B against {unwind_size} B for size(collect())"
    );
    // Differential: the 3.6 rc3 order (`NAMIDB_PROJECT_CREDIT=legacy`)
    // still counts the list twice.
    set_project_credit_legacy_for_tests(Some(true));
    let legacy_carried = smallest_budget(&writer, UNWIND_CARRIED).await;
    set_project_credit_legacy_for_tests(None);
    eprintln!("unwind, rc3 order: the carried list {legacy_carried} B");
    assert!(
        legacy_carried >= unwind_carried + unwind_carried / 2,
        "rc3 needed {legacy_carried} B, now {unwind_carried} B"
    );

    // Same rows with a budget, without one, and on the copying projection.
    let snap = writer.snapshot();
    for (cypher, limit) in [(CARRIED_LIST, carried), (UNWIND_CARRIED, unwind_carried)] {
        let plan = lower(&parse(cypher).unwrap()).unwrap();
        let unbudgeted = execute(&plan, &snap, &params()).await.unwrap();
        let budgeted = run(&writer, cypher, Some(limit)).await.unwrap();
        assert_eq!(budgeted, unbudgeted);
        assert_eq!(unbudgeted.len(), 1);
        set_row_pipeline_for_tests(Some(false));
        let copying = execute(&plan, &snap, &params()).await.unwrap();
        set_row_pipeline_for_tests(None);
        assert_eq!(copying, unbudgeted);
    }
}

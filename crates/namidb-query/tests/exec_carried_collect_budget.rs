//! FIELD2-6 (3.6 gate 3): a `collect()` list carried by `WITH` is charged
//! once. The consuming projection credited the input rows it had dropped only
//! every few thousand rows, so a projection of a few wide rows (one hub and
//! its list) checked the output on top of the still-charged input: the list
//! counted twice and the statement needed about twice the budget of
//! `size(collect())`. Now the smallest budget the list-carrying statement
//! runs under is about that of `size(collect())`, and its rows are the same
//! with or without a budget and with the copying projection
//! (`NAMIDB_ROW_PIPELINE=legacy`).

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

use namidb_query::exec::pipeline::set_row_pipeline_for_tests;
use namidb_query::{
    execute, execute_with_limits, lower, parse, with_query_memory, ExecError, Params,
    QueryMemoryBudget, Row,
};

const DOCS: usize = 1_500;
const BODY: usize = 2_048;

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

async fn run(
    writer: &WriterSession,
    cypher: &str,
    limit: Option<usize>,
) -> Result<Vec<Row>, ExecError> {
    let snap = writer.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    with_query_memory(
        limit.map(|limit| Arc::new(QueryMemoryBudget::new(limit))),
        execute_with_limits(&plan, &snap, &Params::new(), None, None),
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

#[tokio::test(flavor = "current_thread")]
async fn a_carried_collect_list_is_charged_once() {
    let writer = seed("field2-6").await;
    let gathered = DOCS * BODY;
    let size_only = smallest_budget(&writer, SIZE_OF_COLLECT).await;
    let carried = smallest_budget(&writer, CARRIED_LIST).await;
    eprintln!(
        "gathered {gathered} B: size(collect()) needs {size_only} B, the carried list {carried} B"
    );
    // Before the fix the carried list needed the list twice (about 1.75x
    // `size(collect())` here, 59 MiB against 36 MiB in the field).
    assert!(
        carried <= size_only + size_only / 10,
        "the carried list needs {carried} B against {size_only} B for size(collect())"
    );

    // Same rows with a budget, without one, and on the copying projection.
    let snap = writer.snapshot();
    let plan = lower(&parse(CARRIED_LIST).unwrap()).unwrap();
    let unbudgeted = execute(&plan, &snap, &Params::new()).await.unwrap();
    let budgeted = run(&writer, CARRIED_LIST, Some(carried)).await.unwrap();
    assert_eq!(budgeted, unbudgeted);
    assert_eq!(unbudgeted.len(), 1);
    set_row_pipeline_for_tests(Some(false));
    let copying = execute(&plan, &snap, &Params::new()).await.unwrap();
    set_row_pipeline_for_tests(None);
    assert_eq!(copying, unbudgeted);
}

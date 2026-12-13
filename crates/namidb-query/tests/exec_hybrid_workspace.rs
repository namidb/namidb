//! 3.8 S5: `search.hybrid` next to searches that hold the search workspace.
//!
//! - With the workspace free, a hybrid search's legs (a RaBitQ vector base
//!   and an FT4 text base) reserve their read-ahead and answer.
//! - With most of the workspace held by other searches, the same statements
//!   take their read-ahead only from what is left, never wait (the
//!   contended counter does not move), and return the same rows with the
//!   same score bits well within their deadline. (That trimmed read-ahead
//!   never changes results is checked per reader in the storage crate.)
//! - With the whole workspace held, the bytes a search cannot do without
//!   still wait, and the statement ends at its deadline (`Timeout`), not
//!   when the holder lets go.
//! - The `search.hybrid` part histograms count every statement.
//!
//! This file holds one test so the process-wide workspace is its own.

#![cfg(all(feature = "text-index", feature = "vector-index"))]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{
    execute_with_limits, lower, optimize, parse, ExecError, Params, RuntimeValue, StatsCatalog,
};
use namidb_storage::manifest::{
    TextIndexDescriptor, VectorIndexDescriptor, VectorMetric, VectorQuantization,
};
use namidb_storage::search_workspace::{reserve_search_workspace, search_workspace_metrics};
use namidb_storage::{NamespacePaths, NodeWriteRecord, Snapshot, WriterSession};
use object_store::memory::InMemory;

const LABEL: &str = "Doc";
const DIM: usize = 16;
const DOCS: usize = 30_000;
const MIB: usize = 1024 * 1024;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![
                PropertyDef::new("embedding", DataType::FloatVector { dim: DIM as u32 }, true)
                    .unwrap(),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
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

    fn unit(&mut self) -> f32 {
        (self.next() % 10_000) as f32 / 10_000.0 - 0.5
    }

    fn vector(&mut self) -> Vec<f32> {
        let centre = (self.next() % DIM as u64) as usize;
        (0..DIM)
            .map(|axis| if axis == centre { 1.5 } else { 0.0 } + self.unit())
            .collect()
    }

    /// Common words (`c<i>`) and content words whose frequency falls with
    /// their number.
    fn body(&mut self) -> String {
        let len = 12 + self.next() % 24;
        (0..len)
            .map(|_| {
                if self.next() % 100 < 40 {
                    format!("c{}", self.next() % 30)
                } else {
                    let a = self.next() % 2_000;
                    let b = self.next() % 2_000;
                    format!("w{}", a * b / 2_000)
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

const HYBRID: &str = "CALL search.hybrid({label: 'Doc', query_text: $s, text_property: 'body', \
                      query_vector: $v, vector_property: 'embedding', k: 40}) \
                      YIELD node, score RETURN node, score";

async fn hybrid(
    snapshot: &Snapshot<'_>,
    text: &str,
    vector: &[f32],
    deadline: Duration,
) -> Result<Vec<(NodeId, u64)>, ExecError> {
    let query = parse(HYBRID).unwrap();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&query).unwrap(), &catalog);
    let mut params = Params::new();
    params.insert("s".into(), RuntimeValue::String(text.into()));
    params.insert("v".into(), RuntimeValue::Vector(vector.to_vec()));
    let rows = execute_with_limits(
        &plan,
        snapshot,
        &params,
        Some(Instant::now() + deadline),
        None,
    )
    .await?;
    Ok(rows
        .iter()
        .map(|row| {
            let id = match row.get("node") {
                Some(RuntimeValue::Node(node)) => node.id,
                other => panic!("node: {other:?}"),
            };
            let score = match row.get("score") {
                Some(RuntimeValue::Float(score)) => score.to_bits(),
                other => panic!("score: {other:?}"),
            };
            (id, score)
        })
        .collect())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hybrid_takes_free_readahead_and_never_waits_for_it() {
    // Read by every index build and the workspace of this process (this
    // binary's only test): many small vector leaves, a 64 MiB workspace.
    std::env::set_var("NAMIDB_VECTOR_PAGE_ROWS", "80");
    std::env::set_var("NAMIDB_SEARCH_WORKSPACE_MAX_BYTES", (64 * MIB).to_string());
    let mut rng = Rng(38_005);
    let paths = NamespacePaths::new("tenants", NamespaceId::new("s5-hybrid").unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    writer
        .register_vector_index(
            VectorIndexDescriptor {
                name: "doc_emb".into(),
                label: LABEL.into(),
                property: "embedding".into(),
                dim: DIM as u32,
                metric: VectorMetric::Cosine,
                r: 32,
                l_build: 64,
                alpha: 1.2,
                quantization: VectorQuantization::None,
            },
            false,
        )
        .await
        .unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new("doc_text".into(), LABEL.into(), vec!["body".into()]),
            false,
        )
        .await
        .unwrap();
    for _ in 0..DOCS {
        let mut properties = BTreeMap::new();
        properties.insert("embedding".into(), CoreValue::Vec(rng.vector()));
        properties.insert("body".into(), CoreValue::Str(rng.body()));
        writer
            .upsert_node(
                LABEL,
                NodeId::new(),
                &NodeWriteRecord {
                    properties,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    let snapshot = writer.snapshot();

    let queries = (0..6)
        .map(|_| {
            let words = (0..8)
                .map(|_| {
                    if rng.next().is_multiple_of(3) {
                        format!("c{}", rng.next() % 30)
                    } else {
                        format!("w{}", rng.next() % 300)
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            (words, rng.vector())
        })
        .collect::<Vec<_>>();

    let parts_before = namidb_query::exec::parallel_legs::hybrid_part_seconds();
    let mut free = Vec::new();
    for (text, vector) in &queries {
        let rows = hybrid(&snapshot, text, vector, Duration::from_secs(60))
            .await
            .unwrap();
        assert!(!rows.is_empty(), "{text}");
        free.push(rows);
    }
    let parts_after = namidb_query::exec::parallel_legs::hybrid_part_seconds();
    for ((part, before), (_, after)) in parts_before.iter().zip(&parts_after) {
        assert_eq!(after.count - before.count, queries.len() as u64, "{part}");
    }
    let metrics = search_workspace_metrics().expect("the searches opened the workspace");
    assert_eq!(metrics.capacity_bytes, 64 * MIB);
    // One hybrid alone held at most this much at once (both legs).
    let peak = metrics.peak_reserved_bytes;
    assert!(peak > 0);
    assert!(
        metrics.readahead_wanted_bytes > 0,
        "the legs ask for read-ahead: {metrics:?}"
    );

    // Other searches hold most of the workspace: what is left covers both
    // legs at their peak plus the planning share read-ahead never takes
    // (`capacity / max(2 x CPUs, 4)`), so nothing has to wait, while the
    // legs' read-ahead now comes only from that remainder.
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = 64 * MIB / (2 * cpus).max(4);
    let left = (2 * peak + share).min(64 * MIB);
    let held = reserve_search_workspace("other searches", 64 * MIB - left)
        .await
        .unwrap();
    let before = search_workspace_metrics().unwrap();
    for ((text, vector), expected) in queries.iter().zip(&free) {
        let started = Instant::now();
        let rows = hybrid(&snapshot, text, vector, Duration::from_secs(20))
            .await
            .unwrap_or_else(|error| panic!("{text}: {error}"));
        assert_eq!(
            &rows, expected,
            "{text}: read-ahead from a held workspace changed the rows"
        );
        assert!(started.elapsed() < Duration::from_secs(15), "{text}");
    }
    let after = search_workspace_metrics().unwrap();
    assert_eq!(
        after.contended_reservations, before.contended_reservations,
        "no reservation waited: {after:?}"
    );
    assert!(after.readahead_granted_bytes <= after.readahead_wanted_bytes);
    assert!(after.reserved_bytes >= 64 * MIB - left);
    println!(
        "peak {peak} B, left {left} B; read-ahead wanted {} B, granted {} B, trimmed {} times",
        after.readahead_wanted_bytes,
        after.readahead_granted_bytes,
        after.readahead_trimmed_reservations
    );
    drop(held);

    // The whole workspace held: the required bytes wait, up to the deadline.
    let held = reserve_search_workspace("all of it", 64 * MIB)
        .await
        .unwrap();
    let started = Instant::now();
    let (text, vector) = &queries[0];
    let timed_out = hybrid(&snapshot, text, vector, Duration::from_millis(300)).await;
    assert!(
        matches!(timed_out, Err(ExecError::Timeout)),
        "{timed_out:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(search_workspace_metrics().unwrap().interrupted_reservations > 0);
    drop(held);
    assert_eq!(search_workspace_metrics().unwrap().reserved_bytes, 0);
}

//! 3.8 S1: the vector probe width and the first exact re-rank wave, end to
//! end through `CALL search.vector`.
//!
//! - `ef` below the default 64 probes what `ef` 64 probes (3.7's floor) and
//!   returns the same rows; narrowing it is the opt-in
//!   `NAMIDB_VECTOR_EF_NARROWS_PROBE=1`.
//! - A large `k` keeps 3.7's width: `k = 100` without `ef` probes the rows
//!   the default `k = 10` probes, not more.
//! - Every returned row carries its exact score, and recall@100 against the
//!   exact top-100 stays high at the default width.
//!
//! This file holds one test so the process-wide counters are its own.

#![cfg(feature = "vector-index")]

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
use namidb_storage::{NamespacePaths, NodeWriteRecord, Snapshot, WriterSession};
use object_store::memory::InMemory;

const LABEL: &str = "Doc";
const DIM: usize = 16;
const DOCS: usize = 60_000;
/// Leaves of 80 rows: 750 leaves, so the 128-leaf floor is about a sixth of
/// the corpus and a narrower `ef` has room to probe less.
const PAGE_ROWS: &str = "80";

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![PropertyDef::new(
                "embedding",
                DataType::FloatVector { dim: DIM as u32 },
                true,
            )
            .unwrap()],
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

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn unit(&mut self) -> f32 {
        (self.next() % 10_000) as f32 / 10_000.0 - 0.5
    }

    /// A point near one of `DIM` axis-aligned centres.
    fn around(&mut self, centre: usize) -> Vec<f32> {
        (0..DIM)
            .map(|axis| {
                let base = if axis == centre { 1.5 } else { 0.0 };
                base + self.unit()
            })
            .collect()
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na = a.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
    dot / (na * nb)
}

async fn run(snapshot: &Snapshot<'_>, cypher: &str, params: &Params) -> Vec<(NodeId, f64)> {
    let query = parse(cypher).unwrap();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&query).unwrap(), &catalog);
    execute(&plan, snapshot, params)
        .await
        .unwrap_or_else(|error| panic!("execute {cypher}: {error}"))
        .iter()
        .map(|row| {
            let id = match row.get("node") {
                Some(RuntimeValue::Node(node)) => node.id,
                other => panic!("node: {other:?}"),
            };
            let score = match row.get("score") {
                Some(RuntimeValue::Float(score)) => *score,
                other => panic!("score: {other:?}"),
            };
            (id, score)
        })
        .collect()
}

/// `(hits, probed rows, re-ranked rows)` of one statement.
async fn measured(
    snapshot: &Snapshot<'_>,
    query: &[f32],
    k: usize,
    ef: Option<usize>,
) -> (Vec<(NodeId, f64)>, u64, u64) {
    let ef = ef.map_or(String::new(), |ef| format!(", ef: {ef}"));
    let cypher = format!(
        "CALL search.vector({{label: '{LABEL}', property: 'embedding', query: $v, k: {k}{ef}}}) \
         YIELD node, score RETURN node, score"
    );
    let mut params = Params::new();
    params.insert("v".into(), RuntimeValue::Vector(query.to_vec()));
    let before = namidb_storage::vector_telemetry::counters();
    let hits = run(snapshot, &cypher, &params).await;
    let after = namidb_storage::vector_telemetry::counters();
    assert_eq!(
        after.probe_searches - before.probe_searches,
        1,
        "{cypher}: one index probe"
    );
    (
        hits,
        after.probed_rows - before.probed_rows,
        after.rerank_rows - before.rerank_rows,
    )
}

#[tokio::test(flavor = "current_thread")]
async fn ef_below_64_and_large_k_keep_the_3_7_width() {
    // Read by every index build of this process (this binary's only test).
    std::env::set_var("NAMIDB_VECTOR_PAGE_ROWS", PAGE_ROWS);
    let mut rng = Rng(38_001);
    let paths = NamespacePaths::new("tenants", NamespaceId::new("s1-ef-dial").unwrap());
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
    let mut model = BTreeMap::new();
    for _ in 0..DOCS {
        let centre = rng.below(DIM);
        let embedding = rng.around(centre);
        let mut properties = BTreeMap::new();
        properties.insert("embedding".into(), CoreValue::Vec(embedding.clone()));
        let id = NodeId::new();
        writer
            .upsert_node(
                LABEL,
                id,
                &NodeWriteRecord {
                    properties,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        model.insert(id, embedding);
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    let snapshot = writer.snapshot();

    let (mut found, mut wanted) = (0usize, 0usize);
    for _ in 0..6 {
        let centre = rng.below(DIM);
        let query = rng.around(centre);
        let (default_hits, default_rows, _) = measured(&snapshot, &query, 10, None).await;
        let (_, ef64_rows, _) = measured(&snapshot, &query, 10, Some(64)).await;
        let (narrow_hits, narrow_rows, _) = measured(&snapshot, &query, 10, Some(16)).await;
        let (large_hits, large_rows, _) = measured(&snapshot, &query, 100, None).await;
        assert_eq!(default_rows, ef64_rows, "ef 64 is the default width");
        // By default an `ef` below 64 keeps 3.7's floor: the rows and the
        // answer of `ef` 64 (narrowing is the opt-in
        // `NAMIDB_VECTOR_EF_NARROWS_PROBE=1`, covered by the storage unit
        // test).
        assert_eq!(
            narrow_rows, default_rows,
            "ef 16 probes 3.7's floor by default: {narrow_rows} vs {default_rows} rows"
        );
        assert_eq!(narrow_hits, default_hits, "ef 16 answers as ef 64");
        assert_eq!(
            large_rows, default_rows,
            "k = 100 keeps 3.7's width (the 128-leaf floor)"
        );
        assert_eq!(large_hits.len(), 100);
        // Exact scores, best first.
        for hits in [&default_hits, &large_hits] {
            assert!(hits.windows(2).all(|pair| pair[0].1 >= pair[1].1));
            for (id, score) in hits.iter() {
                let exact = cosine(&model[id], &query);
                assert!((exact - score).abs() <= 1e-5, "{exact} vs {score}");
            }
        }
        let mut exact: Vec<(NodeId, f64)> = model
            .iter()
            .map(|(id, embedding)| (*id, cosine(embedding, &query)))
            .collect();
        exact.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let truth: HashSet<NodeId> = exact.iter().take(100).map(|(id, _)| *id).collect();
        found += large_hits
            .iter()
            .filter(|(id, _)| truth.contains(id))
            .count();
        wanted += 100;
    }
    let recall = found as f64 / wanted as f64;
    assert!(recall >= 0.9, "recall@100 {recall}");
    eprintln!("recall@100 at the default width: {recall}");
}

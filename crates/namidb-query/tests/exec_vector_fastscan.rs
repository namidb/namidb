//! 3.8 S2: the FastScan probe and the decoded scan-page tier, end to end
//! through `CALL search.vector`.
//!
//! - The first search decodes the pages it probes into the tier
//!   `vector_scan_pages`; repeating it scans them from there (tier hits,
//!   no misses) and returns the same rows with the same score bits.
//! - Emptying the tier (what the memory guard does) changes nothing but the
//!   work: the next search decodes again and answers the same.
//! - Every returned row carries its exact score, and recall@100 against the
//!   exact top-100 stays high.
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
/// Enough rows that compaction builds the clustered (RaBitQ) base the probe
/// reads, as in `exec_vector_ef_dial`.
const DOCS: usize = 60_000;
/// Leaves of 80 rows: 750 leaves, so a probe of the 128-leaf floor reads a
/// sixth of them.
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

async fn search(snapshot: &Snapshot<'_>, query: &[f32], k: usize) -> Vec<(NodeId, f64)> {
    let cypher = format!(
        "CALL search.vector({{label: '{LABEL}', property: 'embedding', query: $v, k: {k}}}) \
         YIELD node, score RETURN node, score"
    );
    let mut params = Params::new();
    params.insert("v".into(), RuntimeValue::Vector(query.to_vec()));
    run(snapshot, &cypher, &params).await
}

fn bits(hits: &[(NodeId, f64)]) -> Vec<(NodeId, u64)> {
    hits.iter()
        .map(|(id, score)| (*id, score.to_bits()))
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn scan_pages_are_kept_and_answer_as_the_first_search() {
    // Read by every index build of this process (this binary's only test).
    std::env::set_var("NAMIDB_VECTOR_PAGE_ROWS", PAGE_ROWS);
    use namidb_storage::sst::vector::v5::{
        clear_scan_page_cache, scan_page_cache_bytes, scan_page_cache_counts,
    };
    let mut rng = Rng(38_002);
    let paths = NamespacePaths::new("tenants", NamespaceId::new("s2-fastscan").unwrap());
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

    let (budget, _) = scan_page_cache_bytes();
    assert!(budget > 0, "the tier is on by default");
    let tier = namidb_storage::cache_tiers()
        .into_iter()
        .find(|tier| tier.name == "vector_scan_pages")
        .expect("the tier is reported");
    assert_eq!(tier.budget.as_str(), "own");
    assert_eq!(tier.capacity_bytes, budget);

    let (mut found, mut wanted) = (0usize, 0usize);
    for _ in 0..4 {
        let centre = rng.below(DIM);
        let query = rng.around(centre);
        clear_scan_page_cache();
        assert_eq!(scan_page_cache_bytes().1, 0, "cleared");

        let (_, misses_before, _) = scan_page_cache_counts();
        let probes_before = namidb_storage::vector_telemetry::counters().probe_searches;
        let first = search(&snapshot, &query, 100).await;
        assert_eq!(
            namidb_storage::vector_telemetry::counters().probe_searches - probes_before,
            1,
            "the search probes the clustered base"
        );
        let (hits_mid, misses_mid, _) = scan_page_cache_counts();
        assert!(misses_mid > misses_before, "the first search decodes pages");
        let resident = scan_page_cache_bytes().1;
        assert!(resident > 0 && resident <= budget, "{resident} of {budget}");

        let again = search(&snapshot, &query, 100).await;
        let (hits_after, misses_after, _) = scan_page_cache_counts();
        assert_eq!(
            misses_after, misses_mid,
            "a repeat finds every page resident"
        );
        assert!(hits_after > hits_mid, "a repeat scans resident pages");
        assert_eq!(bits(&again), bits(&first), "same rows, same score bits");

        clear_scan_page_cache();
        let cleared = search(&snapshot, &query, 100).await;
        assert_eq!(
            bits(&cleared),
            bits(&first),
            "an emptied tier answers the same"
        );

        assert_eq!(first.len(), 100);
        assert!(first.windows(2).all(|pair| pair[0].1 >= pair[1].1));
        for (id, score) in first.iter() {
            let exact = cosine(&model[id], &query);
            assert!((exact - score).abs() <= 1e-5, "{exact} vs {score}");
        }
        let mut exact: Vec<(NodeId, f64)> = model
            .iter()
            .map(|(id, embedding)| (*id, cosine(embedding, &query)))
            .collect();
        exact.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let truth: HashSet<NodeId> = exact.iter().take(100).map(|(id, _)| *id).collect();
        found += first.iter().filter(|(id, _)| truth.contains(id)).count();
        wanted += 100;
    }
    let recall = found as f64 / wanted as f64;
    assert!(recall >= 0.9, "recall@100 {recall}");
    eprintln!("recall@100 with FastScan: {recall}");
}

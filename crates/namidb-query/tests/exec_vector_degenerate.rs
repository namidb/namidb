//! Degenerate query vectors on the vector index and the flat scan: a query
//! whose components are all negative zero is the zero query on every route
//! and metric, and a cosine query whose norm is subnormal is a well-defined
//! direction both routes rank alike.

#![cfg(feature = "vector-index")]

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

const DIM: u32 = 4;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![
                PropertyDef::new("embedding", DataType::FloatVector { dim: DIM }, false).unwrap(),
                PropertyDef::new("title", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

fn rec(title: &str, emb: &[f32]) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("title".into(), CoreValue::Str(title.into()));
    properties.insert("embedding".into(), CoreValue::Vec(emb.to_vec()));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

const DOCS: [(&str, [f32; 4]); 4] = [
    ("a", [1.0, 0.0, 0.0, 0.0]),
    ("b", [0.0, 1.0, 0.0, 0.0]),
    ("c", [0.9, 0.1, 0.0, 0.0]),
    ("d", [-1.0, 0.2, 0.0, 0.0]),
];

/// The docs, persisted, under a vector index of `metric` when `indexed`.
async fn writer(name: &str, metric: VectorMetric, indexed: bool) -> WriterSession {
    let mut writer = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap();
    if indexed {
        writer
            .register_vector_index(
                VectorIndexDescriptor {
                    name: "doc_emb".into(),
                    label: "Doc".into(),
                    property: "embedding".into(),
                    dim: DIM,
                    metric,
                    r: 32,
                    l_build: 64,
                    alpha: 1.2,
                    quantization: VectorQuantization::None,
                },
                false,
            )
            .await
            .unwrap();
    }
    for (title, emb) in DOCS {
        writer
            .upsert_node("Doc", NodeId::new(), &rec(title, &emb))
            .unwrap();
    }
    writer.flush(schema()).await.unwrap();
    if indexed {
        writer.compact_l0(&schema()).await.unwrap();
    }
    writer
}

async fn titles(writer: &WriterSession, cypher: &str, query: Vec<f32>) -> Vec<String> {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(cypher).unwrap()).unwrap(), &catalog);
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(query));
    execute(&plan, &snapshot, &params)
        .await
        .unwrap()
        .iter()
        .filter_map(|row| match row.get("title") {
            Some(RuntimeValue::String(title)) => Some(title.clone()),
            _ => None,
        })
        .collect()
}

const COSINE_TOP3: &str = "MATCH (d:Doc) RETURN d.title AS title, \
     cosine_similarity(d.embedding, $q) AS score ORDER BY score DESC LIMIT 3";
const SEARCH_TOP3: &str = "CALL search.vector({label: 'Doc', property: 'embedding', \
     query: $q, k: 3}) YIELD node RETURN node.title AS title";

fn sorted(mut titles: Vec<String>) -> Vec<String> {
    titles.sort();
    titles
}

/// A query of negative zeros is the zero query on every route: the index
/// answers it as it answers `+0.0` (cosine: empty, the zero-query guard),
/// and so does the flat scan, whatever each route's zero-query semantics.
#[tokio::test]
async fn negative_zero_cosine_query_matches_the_zero_query_on_both_routes() {
    let indexed = writer("degenerate-neg-zero-idx", VectorMetric::Cosine, true).await;
    let flat = writer("degenerate-neg-zero-flat", VectorMetric::Cosine, false).await;
    let zero = vec![0.0f32; 4];
    assert!(titles(&indexed, COSINE_TOP3, zero.clone()).await.is_empty());
    let flat_zero = sorted(titles(&flat, COSINE_TOP3, zero.clone()).await);
    for query in [vec![-0.0f32; 4], vec![-0.0, 0.0, -0.0, 0.0]] {
        assert!(titles(&indexed, COSINE_TOP3, query.clone())
            .await
            .is_empty());
        assert!(titles(&indexed, SEARCH_TOP3, query.clone())
            .await
            .is_empty());
        assert_eq!(
            sorted(titles(&flat, COSINE_TOP3, query.clone()).await),
            flat_zero
        );
    }
}

/// A query whose norm is subnormal is a direction like any other: both
/// routes rank by it exactly as by the unit query along it.
#[tokio::test]
async fn subnormal_norm_cosine_query_ranks_like_its_direction() {
    let indexed = writer("degenerate-subnormal-idx", VectorMetric::Cosine, true).await;
    let flat = writer("degenerate-subnormal-flat", VectorMetric::Cosine, false).await;
    let tiny = f32::from_bits(1); // the smallest positive subnormal
    let subnormal = vec![tiny, 0.0, 0.0, 0.0];
    let unit = vec![1.0, 0.0, 0.0, 0.0];
    let expected = titles(&flat, COSINE_TOP3, unit.clone()).await;
    assert_eq!(expected, ["a", "c", "b"]);
    assert_eq!(
        titles(&flat, COSINE_TOP3, subnormal.clone()).await,
        expected
    );
    assert_eq!(
        titles(&indexed, COSINE_TOP3, subnormal.clone()).await,
        expected
    );
    assert_eq!(titles(&indexed, SEARCH_TOP3, subnormal).await, expected);
}

/// Dot and Euclidean define a zero query; negative zeros answer exactly as
/// positive ones on the index.
#[tokio::test]
async fn negative_zero_dot_and_euclidean_queries_match_positive_zero() {
    for (metric, name) in [
        (VectorMetric::Dot, "degenerate-dot"),
        (VectorMetric::Euclidean, "degenerate-l2"),
    ] {
        let indexed = writer(&format!("{name}-idx"), metric, true).await;
        let positive = sorted(titles(&indexed, SEARCH_TOP3, vec![0.0; 4]).await);
        let negative = sorted(titles(&indexed, SEARCH_TOP3, vec![-0.0; 4]).await);
        assert_eq!(negative, positive, "{metric:?}");
    }
}

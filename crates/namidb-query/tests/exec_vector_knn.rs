//! End-to-end vector KNN: a `cosine_similarity(...)` ORDER BY over stored
//! embeddings ranks nodes by semantic closeness, with a WHERE pre-filter on the
//! candidate set. This is the Phase 1 "no dedicated operator" path: semantic
//! search expressed through the existing scan + sort + limit operators.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

use namidb_query::parser::{Expression, ExpressionKind, SourceSpan};
use namidb_query::plan::logical::VectorDistance;
use namidb_query::plan::RowCount;
use namidb_query::{execute, lower, parse, LogicalPlan, Params, RuntimeValue};

fn store() -> Arc<dyn ObjectStore> {
    Arc::new(InMemory::new())
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

/// Seed three `:Doc` nodes whose 3-D embeddings point in clearly different
/// directions, plus one with no embedding to exercise the pre-filter.
async fn seed_docs(name: &str) -> WriterSession {
    let mut writer = WriterSession::open(store(), paths(name)).await.unwrap();
    let docs: [(&str, Option<Vec<f32>>); 4] = [
        ("x-ish", Some(vec![1.0, 0.0, 0.0])),
        ("y-ish", Some(vec![0.0, 1.0, 0.0])),
        ("xy-ish", Some(vec![0.9, 0.1, 0.0])),
        ("no-embedding", None),
    ];
    for (title, emb) in docs {
        let mut p = BTreeMap::new();
        p.insert("title".into(), CoreValue::Str(title.into()));
        if let Some(emb) = emb {
            p.insert("embedding".into(), CoreValue::Vec(emb));
        }
        writer
            .upsert_node(
                "Doc",
                NodeId::new(),
                &NodeWriteRecord {
                    properties: p,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer
}

fn titles(rows: &[namidb_query::Row]) -> Vec<String> {
    rows.iter()
        .filter_map(|r| match r.get("title") {
            Some(RuntimeValue::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn cosine_knn_ranks_by_closeness() {
    let writer = seed_docs("knn-rank").await;
    let snap = writer.snapshot();

    // Query along the x axis: x-ish closest, then xy-ish, then y-ish.
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0]));

    let plan = lower(
        &parse(
            "MATCH (d:Doc) WHERE d.embedding IS NOT NULL \
             RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 2",
        )
        .unwrap(),
    )
    .unwrap();

    let rows = execute(&plan, &snap, &params).await.unwrap();
    assert_eq!(
        titles(&rows),
        vec!["x-ish".to_string(), "xy-ish".to_string()]
    );
}

#[tokio::test]
async fn cosine_knn_honors_parameterized_limit() {
    // A parameterized `LIMIT $k` must use the bound value. The vector-search
    // lowering resolves the KNN into an operator that carries the limit; a
    // hardcoded `unwrap_or(10)` default silently ignored $k, returning up to 10
    // rows regardless. Assert $k=1 yields exactly one row (the nearest).
    let writer = seed_docs("knn-param-limit").await;
    let snap = writer.snapshot();

    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0]));
    params.insert("k".into(), RuntimeValue::Integer(1));

    let plan = lower(
        &parse(
            "MATCH (d:Doc) WHERE d.embedding IS NOT NULL \
             RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT $k",
        )
        .unwrap(),
    )
    .unwrap();

    let rows = execute(&plan, &snap, &params).await.unwrap();
    assert_eq!(
        titles(&rows),
        vec!["x-ish".to_string()],
        "LIMIT $k=1 → 1 row"
    );
}

#[tokio::test]
async fn knn_prefilter_excludes_nodes_without_embedding() {
    let writer = seed_docs("knn-prefilter").await;
    let snap = writer.snapshot();

    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(vec![0.0, 1.0, 0.0]));

    // No LIMIT: the WHERE pre-filter must drop the embedding-less node, so only
    // the three real embeddings come back (closest to the y axis first).
    let plan = lower(
        &parse(
            "MATCH (d:Doc) WHERE d.embedding IS NOT NULL \
             RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC",
        )
        .unwrap(),
    )
    .unwrap();

    let rows = execute(&plan, &snap, &params).await.unwrap();
    let got = titles(&rows);
    assert_eq!(got.len(), 3, "the no-embedding doc must be filtered out");
    assert_eq!(got.first().map(String::as_str), Some("y-ish"));
    assert!(!got.iter().any(|t| t == "no-embedding"));
}

#[tokio::test]
async fn typeless_knn_returns_multilabel_once_and_includes_unlabelled() {
    let mut writer = WriterSession::open(store(), paths("knn-typeless"))
        .await
        .unwrap();
    let rec = |title: &str, embedding: Vec<f32>| NodeWriteRecord {
        properties: BTreeMap::from([
            ("title".into(), CoreValue::Str(title.into())),
            ("embedding".into(), CoreValue::Vec(embedding)),
        ]),
        schema_version: 1,
        ..Default::default()
    };
    writer
        .upsert_node_with_labels(
            ["A".to_string(), "B".to_string()],
            NodeId::new(),
            &rec("multi", vec![1.0, 0.0, 0.0]),
        )
        .unwrap();
    writer
        .upsert_node_with_labels(
            Vec::<String>::new(),
            NodeId::new(),
            &rec("bare", vec![0.8, 0.2, 0.0]),
        )
        .unwrap();
    writer
        .upsert_node("C", NodeId::new(), &rec("other", vec![0.0, 1.0, 0.0]))
        .unwrap();
    writer.commit_batch().await.unwrap();

    // Exercise VectorSearch's exact label-less fallback directly. No index can
    // serve a cross-label KNN, so it must scan physical nodes once.
    let plan = LogicalPlan::VectorSearch {
        label: None,
        alias: "d".into(),
        property: "embedding".into(),
        query: Expression {
            kind: ExpressionKind::Parameter("q".into()),
            span: SourceSpan::point(0),
        },
        k: RowCount::Const(10),
        distance: VectorDistance::Cosine,
        score_alias: "score".into(),
        post_filter: None,
    };
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0]));
    let rows = execute(&plan, &writer.snapshot(), &params).await.unwrap();
    let got: Vec<String> = rows
        .iter()
        .map(|row| match row.get("d") {
            Some(RuntimeValue::Node(node)) => match node.properties.get("title") {
                Some(RuntimeValue::String(title)) => title.clone(),
                other => panic!("expected title string, got {other:?}"),
            },
            other => panic!("expected node, got {other:?}"),
        })
        .collect();

    assert_eq!(got, vec!["multi", "bare", "other"]);
}

#[tokio::test]
async fn flat_vector_search_breaks_equal_scores_by_node_id() {
    let mut writer = WriterSession::open(store(), paths("knn-stable-ties"))
        .await
        .unwrap();
    let ids: Vec<NodeId> = [9_u128, 2, 7, 1]
        .into_iter()
        .map(|raw| NodeId::from_uuid(uuid::Uuid::from_bytes(raw.to_be_bytes())))
        .collect();
    for (position, id) in ids.iter().copied().enumerate() {
        writer
            .upsert_node(
                "Doc",
                id,
                &NodeWriteRecord {
                    properties: BTreeMap::from([
                        ("title".into(), CoreValue::Str(format!("equal-{position}"))),
                        ("embedding".into(), CoreValue::Vec(vec![1.0, 0.0, 0.0])),
                    ]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();

    let plan = LogicalPlan::VectorSearch {
        label: Some("Doc".into()),
        alias: "d".into(),
        property: "embedding".into(),
        query: Expression {
            kind: ExpressionKind::Parameter("q".into()),
            span: SourceSpan::point(0),
        },
        k: RowCount::Const(3),
        distance: VectorDistance::Cosine,
        score_alias: "score".into(),
        post_filter: None,
    };
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0]));
    let rows = execute(&plan, &writer.snapshot(), &params).await.unwrap();
    let got: Vec<NodeId> = rows
        .iter()
        .map(|row| match row.get("d") {
            Some(RuntimeValue::Node(node)) => node.id,
            other => panic!("expected node result, got {other:?}"),
        })
        .collect();
    let mut expected = ids;
    expected.sort_unstable();
    expected.truncate(3);
    assert_eq!(
        got, expected,
        "equal vector scores require a deterministic cross-path tie-break"
    );
}

/// Counts the bytes every GET returns, HEADs aside.
#[derive(Debug)]
struct ByteCountingStore {
    inner: Arc<dyn ObjectStore>,
    bytes: std::sync::atomic::AtomicU64,
}

impl std::fmt::Display for ByteCountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ByteCountingStore({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for ByteCountingStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }
    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }
    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        let head = options.head;
        let result = self.inner.get_opts(location, options).await?;
        if !head {
            self.bytes.fetch_add(
                result.range.end - result.range.start,
                std::sync::atomic::Ordering::SeqCst,
            );
        }
        Ok(result)
    }
    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }
}

/// The exact scan scores from the embedding alone and loads only the top-k
/// whole. It used to read every node of the label in full, so a label with a
/// long text per node cost the text of every node for a k of 1.
#[tokio::test]
async fn flat_vector_search_reads_only_embeddings_until_it_has_the_top_k() {
    let counting = Arc::new(ByteCountingStore {
        inner: store(),
        bytes: Default::default(),
    });
    let shared: Arc<dyn ObjectStore> = counting.clone();
    let mut writer = WriterSession::open(shared.clone(), paths("knn-flat-projected"))
        .await
        .unwrap();
    // Text that does not compress, so reading it shows up in the byte count.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut text = |len: usize| {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                char::from(b'a' + (state % 26) as u8)
            })
            .collect::<String>()
    };
    const DOCS: usize = 400;
    const BODY: usize = 32 * 1024;
    for i in 0..DOCS {
        let properties = BTreeMap::from([
            ("title".into(), CoreValue::Str(format!("doc-{i}"))),
            ("body".into(), CoreValue::Str(text(BODY))),
            ("embedding".into(), CoreValue::Vec(vec![1.0, i as f32, 0.0])),
        ]);
        writer
            .upsert_node(
                "Doc",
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
    writer
        .flush(namidb_core::schema::Schema::default())
        .await
        .unwrap();
    drop(writer);
    let reader = WriterSession::open(shared, paths("knn-flat-projected"))
        .await
        .unwrap();

    let plan = LogicalPlan::VectorSearch {
        label: Some("Doc".into()),
        alias: "d".into(),
        property: "embedding".into(),
        query: Expression {
            kind: ExpressionKind::Parameter("q".into()),
            span: SourceSpan::point(0),
        },
        k: RowCount::Const(1),
        distance: VectorDistance::Cosine,
        score_alias: "score".into(),
        post_filter: None,
    };
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0]));
    let before = counting.bytes.load(std::sync::atomic::Ordering::SeqCst);
    let rows = execute(&plan, &reader.snapshot(), &params).await.unwrap();
    let read = counting.bytes.load(std::sync::atomic::Ordering::SeqCst) - before;

    let [row] = rows.as_slice() else {
        panic!("expected one row, got {}", rows.len())
    };
    let Some(RuntimeValue::Node(node)) = row.get("d") else {
        panic!("expected a node")
    };
    // The winner is still the whole node.
    assert_eq!(
        node.properties.get("title"),
        Some(&RuntimeValue::String("doc-0".into()))
    );
    assert!(node.properties.contains_key("body"));
    let all_bodies = (DOCS * BODY) as u64;
    assert!(
        read < all_bodies / 4,
        "read {read} bytes, the bodies alone are {all_bodies}"
    );
}

/// `search.vector` with a selective metadata filter and no index to serve
/// it: the filter is evaluated on its own column first, and only the nodes it
/// admits are read whole. Same hits as evaluating it on whole nodes,
/// including a node without the property (null never passes).
#[tokio::test]
async fn flat_vector_search_with_a_selective_filter_reads_only_admitted_nodes() {
    let counting = Arc::new(ByteCountingStore {
        inner: store(),
        bytes: Default::default(),
    });
    let shared: Arc<dyn ObjectStore> = counting.clone();
    let mut writer = WriterSession::open(shared.clone(), paths("knn-flat-filtered"))
        .await
        .unwrap();
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut text = |len: usize| {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                char::from(b'a' + (state % 26) as u8)
            })
            .collect::<String>()
    };
    const DOCS: usize = 400;
    const BODY: usize = 32 * 1024;
    let put = |writer: &mut WriterSession, properties: BTreeMap<String, CoreValue>| {
        writer
            .upsert_node(
                "Doc",
                NodeId::new(),
                &NodeWriteRecord {
                    properties,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    };
    for i in 0..DOCS {
        put(
            &mut writer,
            BTreeMap::from([
                ("title".into(), CoreValue::Str(format!("doc-{i}"))),
                ("kind".into(), CoreValue::Str(format!("k{}", i % 50))),
                ("body".into(), CoreValue::Str(text(BODY))),
                ("embedding".into(), CoreValue::Vec(vec![1.0, i as f32, 0.0])),
            ]),
        );
    }
    // The best match of all, without a `kind`.
    put(
        &mut writer,
        BTreeMap::from([
            ("title".into(), CoreValue::Str("no-kind".into())),
            ("embedding".into(), CoreValue::Vec(vec![1.0, 0.0, 0.0])),
        ]),
    );
    writer.commit_batch().await.unwrap();
    writer
        .flush(namidb_core::schema::Schema::default())
        .await
        .unwrap();
    drop(writer);
    let reader = WriterSession::open(shared, paths("knn-flat-filtered"))
        .await
        .unwrap();

    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0]));
    let run = |filter: &str| {
        let cypher = format!(
            "CALL search.vector({{label: 'Doc', property: 'embedding', query: $q, k: 3, \
             filter: {filter}}}) YIELD node, score RETURN node.title AS title, \
             size(node.body) AS body"
        );
        let plan = lower(&parse(&cypher).unwrap()).unwrap();
        let snapshot = reader.snapshot();
        let params = params.clone();
        let counting = counting.clone();
        async move {
            let before = counting.bytes.load(std::sync::atomic::Ordering::SeqCst);
            let rows = execute(&plan, &snapshot, &params).await.unwrap();
            let read = counting.bytes.load(std::sync::atomic::Ordering::SeqCst) - before;
            for row in &rows {
                // Winners are whole nodes.
                assert_eq!(row.get("body"), Some(&RuntimeValue::Integer(BODY as i64)));
            }
            (titles(&rows), read)
        }
    };
    let all_bodies = (DOCS * BODY) as u64;

    let (hits, read) = run("{kind: 'k7'}").await;
    assert_eq!(hits, ["doc-7", "doc-57", "doc-107"]);
    // Point reads of 8 nodes fetch the pages around them, never the label.
    assert!(
        read < all_bodies / 2,
        "read {read} bytes for 8 admitted nodes, the bodies alone are {all_bodies}"
    );
    let (hits, _) = run("{kind: ['k3', 'k4']}").await;
    assert_eq!(hits, ["doc-3", "doc-4", "doc-53"]);
    // `no-kind` scores best, but a missing property is null and fails `<>`.
    let (hits, _) = run("{kind: {ne: 'k0'}}").await;
    assert_eq!(hits, ["doc-1", "doc-2", "doc-3"]);
    let (hits, _) = run("{kind: 'missing'}").await;
    assert!(hits.is_empty());
}

// ── RFC-030 indexed path: freshness (delta-union) + filtered ANN ──────────
// These exercise the Vamana index + the optimizer's VectorSearch rewrite, so
// they run the full `optimize` pass with a catalog and require the feature.
#[cfg(feature = "vector-index")]
mod indexed {
    use super::*;
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
    use namidb_query::{optimize, StatsCatalog};
    use namidb_storage::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
    use object_store::ObjectStoreExt;

    const DIM: u32 = 4;
    const KNN3: &str = "MATCH (d:Doc) WHERE d.embedding IS NOT NULL \
         RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
         ORDER BY score DESC LIMIT 3";

    fn schema() -> Schema {
        SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![
                    PropertyDef::new("embedding", DataType::FloatVector { dim: DIM }, false)
                        .unwrap(),
                    PropertyDef::new("kind", DataType::Utf8, true)
                        .unwrap()
                        .with_indexed(true),
                    PropertyDef::new("vigente", DataType::Bool, true)
                        .unwrap()
                        .with_indexed(true),
                    PropertyDef::new("title", DataType::Utf8, true).unwrap(),
                ],
            })
            .unwrap()
            .build()
    }

    fn rec(title: &str, kind: &str, emb: Vec<f32>) -> NodeWriteRecord {
        let mut p = BTreeMap::new();
        p.insert("title".into(), CoreValue::Str(title.into()));
        p.insert("kind".into(), CoreValue::Str(kind.into()));
        p.insert("vigente".into(), CoreValue::Bool(kind == "Y"));
        p.insert("embedding".into(), CoreValue::Vec(emb));
        NodeWriteRecord {
            properties: p,
            schema_version: 1,
            ..Default::default()
        }
    }

    /// Low-level/imported data can be schemaless even when the current vector
    /// declaration is stricter. The vector index correctly omits this row, while
    /// an exact flat KNN would reject its non-vector embedding. Tests use it as a
    /// canary: a successful indexed short page proves execution did not silently
    /// fall back to a corpus scan.
    fn non_vector_canary(title: &str, kind: &str) -> NodeWriteRecord {
        let mut record = rec(title, kind, vec![1.0, 0.0, 0.0, 0.0]);
        record
            .properties
            .insert("embedding".into(), CoreValue::Str("not-a-vector".into()));
        record
    }

    /// Register a Doc cosine index, write the docs across two L0 SSTs, and
    /// compact so the `.vg` is materialised. Returns the writer + title→id map.
    async fn build_index(
        name: &str,
        docs: &[(&str, &str, Vec<f32>)],
    ) -> (WriterSession, BTreeMap<String, NodeId>) {
        let mut w = WriterSession::open(store(), paths(name)).await.unwrap();
        w.register_vector_index(
            VectorIndexDescriptor {
                name: "doc_emb".into(),
                label: "Doc".into(),
                property: "embedding".into(),
                dim: DIM,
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
        let mut ids = BTreeMap::new();
        let half = docs.len().div_ceil(2);
        for (i, (title, kind, emb)) in docs.iter().enumerate() {
            let id = NodeId::new();
            ids.insert(title.to_string(), id);
            w.upsert_node("Doc", id, &rec(title, kind, emb.clone()))
                .unwrap();
            if i + 1 == half {
                w.flush(schema()).await.unwrap(); // L0 #1
            }
        }
        w.flush(schema()).await.unwrap(); // L0 #2
        w.compact_l0(&schema()).await.unwrap(); // build the .vg
        (w, ids)
    }

    async fn run(w: &WriterSession, cypher: &str, q: Vec<f32>) -> Vec<namidb_query::Row> {
        let snap = w.snapshot();
        let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
        let plan = optimize(lower(&parse(cypher).unwrap()).unwrap(), &catalog);
        let mut params = Params::new();
        params.insert("q".into(), RuntimeValue::Vector(q));
        execute(&plan, &snap, &params).await.unwrap()
    }

    fn cos(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
        let na = a.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
        let nb = b.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na * nb)
        }
    }

    /// Exact brute-force top-k titles over a live (title, embedding) set.
    fn exact_topk(live: &[(String, Vec<f32>)], q: &[f32], k: usize) -> Vec<String> {
        let mut s: Vec<(f64, String)> = live.iter().map(|(t, e)| (cos(e, q), t.clone())).collect();
        s.sort_by(|a, b| b.0.total_cmp(&a.0));
        s.truncate(k);
        s.into_iter().map(|(_, t)| t).collect()
    }

    #[tokio::test]
    async fn index_knn_equals_flat_and_sees_fresh_memtable_writes() {
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("c", "Y", vec![0.0, 0.0, 1.0, 0.0]),
            ("d", "Y", vec![0.0, 0.0, 0.0, 1.0]),
            ("e", "X", vec![0.9, 0.1, 0.0, 0.0]),
            ("f", "Y", vec![0.1, 0.0, 0.9, 0.0]),
        ];
        let (mut w, ids) = build_index("idx-fresh", &docs).await;
        let q = vec![1.0, 0.0, 0.0, 0.0];

        // Baseline: index path (no delta) equals the exact flat KNN.
        let live0: Vec<(String, Vec<f32>)> = docs
            .iter()
            .map(|(t, _, e)| (t.to_string(), e.clone()))
            .collect();
        assert_eq!(
            titles(&run(&w, KNN3, q.clone()).await),
            exact_topk(&live0, &q, 3)
        );

        // Fresh memtable writes the index has NOT absorbed: a brand-new top hit,
        // an update that moves `b` onto the query, and a delete of the old #1.
        w.upsert_node("Doc", NodeId::new(), &rec("new", "X", q.clone()))
            .unwrap();
        w.upsert_node("Doc", ids["b"], &rec("b", "X", vec![0.99, 0.01, 0.0, 0.0]))
            .unwrap();
        w.tombstone_node("Doc", ids["a"]).unwrap();
        w.commit_batch().await.unwrap();

        let got = titles(&run(&w, KNN3, q.clone()).await);

        // Exact flat KNN over the live set: `a` removed, `b` moved, `new` added.
        let mut live1: Vec<(String, Vec<f32>)> = docs
            .iter()
            .filter(|(t, _, _)| *t != "a")
            .map(|(t, _, e)| {
                let emb = if *t == "b" {
                    vec![0.99, 0.01, 0.0, 0.0]
                } else {
                    e.clone()
                };
                (t.to_string(), emb)
            })
            .collect();
        live1.push(("new".to_string(), q.clone()));

        assert_eq!(
            got,
            exact_topk(&live1, &q, 3),
            "ANN+delta must equal flat KNN"
        );
        assert!(
            got.contains(&"new".to_string()),
            "fresh memtable node visible"
        );
        assert!(!got.contains(&"a".to_string()), "deleted node excluded");
    }

    /// A write burst far larger than `k` sits unindexed in the memtable
    /// (inserts, re-embeddings of indexed rows, deletes) across several
    /// commits. The index route takes only the fresh rows whose quantised
    /// bounds can reach the top-k, so it must still equal exact KNN over the
    /// live set after every commit, with and without a property filter.
    #[tokio::test]
    async fn index_knn_over_a_large_fresh_burst_equals_exact_knn() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
        };
        let mut vector = || (0..DIM).map(|_| next()).collect::<Vec<f32>>();
        let base: Vec<(String, String, Vec<f32>)> = (0..240)
            .map(|i| {
                let kind = if i % 3 == 0 { "Y" } else { "X" };
                (format!("base{i}"), kind.to_string(), vector())
            })
            .collect();
        let docs: Vec<(&str, &str, Vec<f32>)> = base
            .iter()
            .map(|(t, k, e)| (t.as_str(), k.as_str(), e.clone()))
            .collect();
        let (mut w, ids) = build_index("idx-burst", &docs).await;
        let mut live: BTreeMap<String, (String, Vec<f32>)> = base
            .iter()
            .map(|(t, k, e)| (t.clone(), (k.clone(), e.clone())))
            .collect();
        let mut fresh_ids: BTreeMap<String, NodeId> = BTreeMap::new();
        const KNN10: &str = "MATCH (d:Doc) WHERE d.embedding IS NOT NULL \
             RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 10";
        const KNN10_Y: &str = "MATCH (d:Doc) WHERE d.embedding IS NOT NULL AND d.kind = 'Y' \
             RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 10";
        for round in 0..4 {
            for i in 0..150 {
                let title = format!("fresh{round}-{i}");
                let kind = if i % 3 == 0 { "Y" } else { "X" };
                let id = NodeId::new();
                let embedding = vector();
                w.upsert_node("Doc", id, &rec(&title, kind, embedding.clone()))
                    .unwrap();
                fresh_ids.insert(title.clone(), id);
                live.insert(title, (kind.to_string(), embedding));
            }
            for i in (round * 20)..(round * 20 + 20) {
                let title = format!("base{i}");
                let kind = live[&title].0.clone();
                let embedding = vector();
                w.upsert_node("Doc", ids[&title], &rec(&title, &kind, embedding.clone()))
                    .unwrap();
                live.insert(title, (kind, embedding));
            }
            for i in (round * 10)..(round * 10 + 10) {
                let title = format!("base{}", 120 + i);
                w.tombstone_node("Doc", ids[&title]).unwrap();
                live.remove(&title);
            }
            if round > 0 {
                let title = format!("fresh{}-{}", round - 1, 7);
                w.tombstone_node("Doc", fresh_ids[&title]).unwrap();
                live.remove(&title);
            }
            w.commit_batch().await.unwrap();
            for _ in 0..8 {
                let q = vector();
                let all: Vec<(String, Vec<f32>)> = live
                    .iter()
                    .map(|(t, (_, e))| (t.clone(), e.clone()))
                    .collect();
                assert_eq!(
                    titles(&run(&w, KNN10, q.clone()).await),
                    exact_topk(&all, &q, 10),
                    "round {round}: unfiltered"
                );
                let ys: Vec<(String, Vec<f32>)> = live
                    .iter()
                    .filter(|(_, (k, _))| k == "Y")
                    .map(|(t, (_, e))| (t.clone(), e.clone()))
                    .collect();
                assert_eq!(
                    titles(&run(&w, KNN10_Y, q.clone()).await),
                    exact_topk(&ys, &q, 10),
                    "round {round}: filtered"
                );
            }
        }
    }

    #[tokio::test]
    async fn undecodable_vector_index_with_full_delta_falls_back_to_flat() {
        // Regression: storage used to collapse "the .vg failed to decode" into
        // an empty hit list. If the fresh memtable delta alone could fill k, the
        // executor then returned that delta without flat-scanning the persisted
        // corpus, potentially omitting a much better neighbour.
        let backing = store();
        let p = paths("idx-corrupt-with-delta");
        let mut w = WriterSession::open(backing.clone(), p.clone())
            .await
            .unwrap();
        w.register_vector_index(
            VectorIndexDescriptor {
                name: "doc_emb".into(),
                label: "Doc".into(),
                property: "embedding".into(),
                dim: DIM,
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
        w.upsert_node(
            "Doc",
            NodeId::new(),
            &rec("persisted-best", "X", vec![1.0, 0.0, 0.0, 0.0]),
        )
        .unwrap();
        w.flush(schema()).await.unwrap();
        w.upsert_node(
            "Doc",
            NodeId::new(),
            &rec("persisted-far", "X", vec![0.0, 0.0, 1.0, 0.0]),
        )
        .unwrap();
        w.flush(schema()).await.unwrap();
        w.compact_l0(&schema()).await.unwrap();

        let vg_path = {
            let snap = w.snapshot();
            snap.manifest()
                .manifest
                .ssts
                .iter()
                .find(|d| d.kind == namidb_storage::manifest::SstKind::VectorGraph)
                .expect("compaction builds .vg")
                .path
                .clone()
        };
        let absolute = format!("{}/{}", p.namespace_prefix().as_ref(), vg_path);
        backing
            .put(
                &object_store::path::Path::from(absolute.clone()),
                object_store::PutPayload::from_static(b"NAMIVG00corrupt"),
            )
            .await
            .unwrap();

        // One inferior fresh candidate is enough to fill LIMIT 1. It must not
        // mask the persisted exact best merely because the graph is unreadable.
        w.upsert_node(
            "Doc",
            NodeId::new(),
            &rec("fresh-inferior", "X", vec![0.0, 1.0, 0.0, 0.0]),
        )
        .unwrap();
        w.commit_batch().await.unwrap();

        let cypher = "MATCH (d:Doc) RETURN d.title AS title, \
             cosine_similarity(d.embedding, $q) AS score ORDER BY score DESC LIMIT 1";
        let got = titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await);
        assert_eq!(got, vec!["persisted-best".to_string()]);

        // A rollback janitor can remove a newer optional object entirely. Use
        // a fresh cache-free session so the next query must observe NotFound,
        // not the corrupt bytes retained by the first session's raw cache.
        backing
            .delete(&object_store::path::Path::from(absolute))
            .await
            .unwrap();
        drop(w);
        let reopened =
            WriterSession::open_with_caches(backing, p, namidb_storage::SessionCaches::none())
                .await
                .unwrap();
        let got = titles(&run(&reopened, cypher, vec![1.0, 0.0, 0.0, 0.0]).await);
        assert_eq!(
            got,
            vec!["persisted-best".to_string()],
            "a missing .vg must select the same exact flat fallback"
        );
    }

    #[tokio::test]
    async fn index_knn_sees_flushed_but_uncompacted_l0_writes() {
        // A node flushed to an L0 SST but NOT yet compacted into the `.vg` lives
        // in neither the index (uncompacted) nor the memtable (cleared on flush).
        // The L0 freshness gate must fall back to the exact flat scan so the
        // indexed query still sees it. (Regression: the gate matched `scope ==
        // label`, but id-primary node SSTs flush with an empty scope, so it was
        // dead — this window silently returned stale top-k.)
        let docs = vec![
            ("a", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 0.0, 1.0, 0.0]),
            ("c", "Y", vec![0.0, 0.0, 0.0, 1.0]),
            ("d", "Y", vec![0.1, 0.9, 0.0, 0.0]),
        ];
        let (mut w, _) = build_index("idx-l0-window", &docs).await;
        let q = vec![1.0, 0.0, 0.0, 0.0];

        // New top hit, flushed to L0 but deliberately NOT compacted.
        w.upsert_node("Doc", NodeId::new(), &rec("fresh-top", "X", q.clone()))
            .unwrap();
        w.flush(schema()).await.unwrap();

        let got = titles(&run(&w, KNN3, q.clone()).await);
        assert!(
            got.contains(&"fresh-top".to_string()),
            "flushed-but-uncompacted L0 node must be visible (got {got:?})"
        );
        assert_eq!(got.first().map(String::as_str), Some("fresh-top"));
    }

    #[tokio::test]
    async fn source_filter_runs_before_embedding_in_exact_fallback() {
        let docs = vec![
            ("x1", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("x2", "X", vec![0.8, 0.2, 0.0, 0.0]),
            ("y1", "Y", vec![0.0, 1.0, 0.0, 0.0]),
        ];
        let (mut w, _) = build_index("idx-prefilter-before-score", &docs).await;

        // Make the persisted vector index stale so VectorSearch must use its
        // exact label-scan fallback. This Y row is excluded by the source WHERE,
        // but its malformed embedding used to be scored first and abort the
        // whole query.
        w.upsert_node(
            "Doc",
            NodeId::new(),
            &non_vector_canary("excluded-malformed", "Y"),
        )
        .unwrap();
        w.flush(schema()).await.unwrap();

        let cypher = "MATCH (d:Doc) WHERE d.kind = 'X' \
             RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 2";
        assert_eq!(
            titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await),
            vec!["x1".to_string(), "x2".to_string()],
            "a source-filtered malformed embedding must never be scored"
        );
    }

    #[tokio::test]
    async fn index_knn_label_filter_is_applied_not_dropped() {
        // The top hit by score is the WRONG kind: if the WHERE were dropped it
        // would surface; with filtered ANN it must be excluded.
        let docs = vec![
            ("p1", "Y", vec![1.0, 0.0, 0.0, 0.0]), // closest, but kind Y
            ("p2", "X", vec![0.95, 0.05, 0.0, 0.0]),
            ("p3", "X", vec![0.9, 0.1, 0.0, 0.0]),
            ("p4", "Y", vec![0.0, 1.0, 0.0, 0.0]),
            ("p5", "X", vec![0.0, 0.0, 1.0, 0.0]),
        ];
        let (w, _) = build_index("idx-label", &docs).await;
        let q = vec![1.0, 0.0, 0.0, 0.0];

        let cypher = "MATCH (d:Doc) WHERE d.kind = 'X' \
             RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 2";
        let got = titles(&run(&w, cypher, q).await);
        assert_eq!(got, vec!["p2".to_string(), "p3".to_string()]);
        assert!(
            !got.contains(&"p1".to_string()),
            "wrong-kind top hit excluded"
        );
    }

    #[tokio::test]
    async fn index_knn_threshold_returns_only_passing() {
        let docs = vec![
            ("near1", "X", vec![1.0, 0.0, 0.0, 0.0]),   // 1.000
            ("near2", "X", vec![0.95, 0.05, 0.0, 0.0]), // ~0.999
            ("mid", "Y", vec![0.7, 0.3, 0.0, 0.0]),     // ~0.919
            ("far1", "Y", vec![0.0, 1.0, 0.0, 0.0]),    // 0.0
            ("far2", "X", vec![0.0, 0.0, 1.0, 0.0]),    // 0.0
        ];
        let (w, _) = build_index("idx-thresh", &docs).await;
        let q = vec![1.0, 0.0, 0.0, 0.0];

        // Threshold 0.95: only near1 + near2 clear it.
        let cypher = "MATCH (d:Doc) WHERE cosine_similarity(d.embedding, $q) >= 0.95 \
             RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 10";
        let got = titles(&run(&w, cypher, q).await);
        assert_eq!(got, vec!["near1".to_string(), "near2".to_string()]);
        assert!(!got.iter().any(|t| t == "mid" || t == "far1" || t == "far2"));
    }

    /// Regression: a real terminal-`RETURN` KNN must *reach* the index — its
    /// optimized plan has to contain a `VectorSearch`. The result-equivalence
    /// tests above would pass even if the rewrite never fired (the flat fallback
    /// is exact), so this asserts the indexed path itself is taken.
    #[tokio::test]
    async fn cypher_knn_actually_reaches_the_index() {
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("c", "Y", vec![0.0, 0.0, 1.0, 0.0]),
            ("e", "Y", vec![0.0, 0.0, 0.0, 1.0]),
        ];
        let (w, _) = build_index("idx-reach", &docs).await;
        let snap = w.snapshot();
        let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);

        // Plain KNN, terminal RETURN, no WHERE (Project sits outside the TopN).
        let plain = optimize(
            lower(
                &parse(
                    "MATCH (d:Doc) RETURN d.title AS title, \
                     cosine_similarity(d.embedding, $q) AS score \
                     ORDER BY score DESC LIMIT 3",
                )
                .unwrap(),
            )
            .unwrap(),
            &catalog,
        );
        assert!(
            serde_json::to_string(&plain)
                .unwrap()
                .contains("VectorSearch"),
            "terminal-RETURN KNN must rewrite to the indexed VectorSearch path"
        );

        // The entity-resolution pattern: label filter + similarity threshold.
        // References only `d`, so it folds into `post_filter` and still rewrites.
        let filtered = optimize(
            lower(
                &parse(
                    "MATCH (d:Doc) WHERE d.kind = 'X' \
                     AND cosine_similarity(d.embedding, $q) >= 0.5 \
                     RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
                     ORDER BY score DESC LIMIT 3",
                )
                .unwrap(),
            )
            .unwrap(),
            &catalog,
        );
        assert!(
            serde_json::to_string(&filtered)
                .unwrap()
                .contains("VectorSearch"),
            "filtered KNN (label + threshold) must also reach the index"
        );
    }

    /// WITH-based KNN shapes must ALSO reach the index. Real lowering emits a
    /// Project directly above the TopN per stage, so a WITH stage produces
    /// Project{Project{TopN}} — which the rewrite used to miss, silently
    /// flat-scanning despite the index.
    #[tokio::test]
    async fn with_based_knn_reaches_the_index() {
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("c", "Y", vec![0.0, 0.0, 1.0, 0.0]),
        ];
        let (w, _) = build_index("idx-with-reach", &docs).await;
        let snap = w.snapshot();
        let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);

        for cypher in [
            // WITH carrying the score forward, then RETURN.
            "MATCH (d:Doc) WITH d, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 3 RETURN d.title AS title, score",
            // WITH ordering by the distance expression, projecting only d.
            "MATCH (d:Doc) WITH d ORDER BY cosine_similarity(d.embedding, $q) DESC \
             LIMIT 3 RETURN d.title AS title",
        ] {
            let plan = optimize(lower(&parse(cypher).unwrap()).unwrap(), &catalog);
            assert!(
                serde_json::to_string(&plan)
                    .unwrap()
                    .contains("VectorSearch"),
                "WITH-based KNN must reach the index, plan: {cypher}"
            );
        }
    }

    #[tokio::test]
    async fn with_where_after_limit_filters_post_k_without_refill() {
        let docs = vec![
            ("top-excluded", "Y", vec![1.0, 0.0, 0.0, 0.0]),
            ("second-kept", "X", vec![0.9, 0.1, 0.0, 0.0]),
            ("third-x", "X", vec![0.8, 0.2, 0.0, 0.0]),
        ];
        let (w, _) = build_index("idx-post-k-filter", &docs).await;
        let cypher = "MATCH (d:Doc) \
             WITH d, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 2 WHERE d.kind = 'X' \
             RETURN d.title AS title, score";

        assert_eq!(
            titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await),
            vec!["second-kept".to_string()],
            "the post-k WHERE may shorten the page; it must not pull in rank 3"
        );
    }

    /// Build a `.vg` for an arbitrary metric (mirrors `build_index`, which is
    /// cosine-only).
    async fn build_index_metric(
        name: &str,
        metric: VectorMetric,
        docs: &[(&str, &str, Vec<f32>)],
    ) -> WriterSession {
        build_index_q(name, metric, VectorQuantization::None, docs).await
    }

    async fn build_index_q(
        name: &str,
        metric: VectorMetric,
        quantization: VectorQuantization,
        docs: &[(&str, &str, Vec<f32>)],
    ) -> WriterSession {
        let mut w = WriterSession::open(store(), paths(name)).await.unwrap();
        w.register_vector_index(
            VectorIndexDescriptor {
                name: "doc_emb".into(),
                label: "Doc".into(),
                property: "embedding".into(),
                dim: DIM,
                metric,
                r: 32,
                l_build: 64,
                alpha: 1.2,
                quantization,
            },
            false,
        )
        .await
        .unwrap();
        let half = docs.len().div_ceil(2);
        for (i, (title, kind, emb)) in docs.iter().enumerate() {
            w.upsert_node("Doc", NodeId::new(), &rec(title, kind, emb.clone()))
                .unwrap();
            if i + 1 == half {
                w.flush(schema()).await.unwrap();
            }
        }
        w.flush(schema()).await.unwrap();
        w.compact_l0(&schema()).await.unwrap();
        w
    }

    fn exact_topk_dot(live: &[(String, Vec<f32>)], q: &[f32], k: usize) -> Vec<String> {
        let mut s: Vec<(f64, String)> = live
            .iter()
            .map(|(t, e)| {
                let dot: f64 = e.iter().zip(q).map(|(x, y)| *x as f64 * *y as f64).sum();
                (dot, t.clone())
            })
            .collect();
        s.sort_by(|a, b| b.0.total_cmp(&a.0));
        s.truncate(k);
        s.into_iter().map(|(_, t)| t).collect()
    }

    fn exact_topk_l2(live: &[(String, Vec<f32>)], q: &[f32], k: usize) -> Vec<String> {
        let mut s: Vec<(f64, String)> = live
            .iter()
            .map(|(t, e)| {
                let d: f64 = e
                    .iter()
                    .zip(q)
                    .map(|(x, y)| {
                        let d = *x as f64 - *y as f64;
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt();
                (d, t.clone())
            })
            .collect();
        s.sort_by(|a, b| a.0.total_cmp(&b.0));
        s.truncate(k);
        s.into_iter().map(|(_, t)| t).collect()
    }

    #[tokio::test]
    async fn dot_knn_reaches_index_and_matches_bruteforce() {
        // Dot is magnitude-sensitive: `a` (largest magnitude along x) beats the
        // unit `b`. The rewrite must fire (DESC) and the index score = raw dot.
        let docs = vec![
            ("a", "X", vec![2.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("c", "Y", vec![0.0, 1.0, 0.0, 0.0]),
            ("e", "Y", vec![0.5, 0.5, 0.0, 0.0]),
        ];
        let w = build_index_metric("idx-dot", VectorMetric::Dot, &docs).await;
        let snap = w.snapshot();
        let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
        let cypher = "MATCH (d:Doc) RETURN d.title AS title, \
             dot_product(d.embedding, $q) AS score ORDER BY score DESC LIMIT 3";
        let plan = optimize(lower(&parse(cypher).unwrap()).unwrap(), &catalog);
        assert!(
            serde_json::to_string(&plan)
                .unwrap()
                .contains("VectorSearch"),
            "dot KNN must reach the index"
        );
        let q = vec![1.0, 0.0, 0.0, 0.0];
        let got = titles(&run(&w, cypher, q.clone()).await);
        let live: Vec<(String, Vec<f32>)> = docs
            .iter()
            .map(|(t, _, e)| (t.to_string(), e.clone()))
            .collect();
        assert_eq!(got, exact_topk_dot(&live, &q, 3));
    }

    #[tokio::test]
    async fn euclidean_knn_reaches_index_and_matches_bruteforce() {
        // Euclidean is nearest-first ASC; the rewrite must fire on ASC and the
        // index score = L2 distance, ranked ascending.
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("c", "Y", vec![0.9, 0.1, 0.0, 0.0]),
            ("e", "Y", vec![0.0, 0.0, 1.0, 0.0]),
        ];
        let w = build_index_metric("idx-l2", VectorMetric::Euclidean, &docs).await;
        let snap = w.snapshot();
        let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
        let cypher = "MATCH (d:Doc) RETURN d.title AS title, \
             euclidean_distance(d.embedding, $q) AS score ORDER BY score ASC LIMIT 3";
        let plan = optimize(lower(&parse(cypher).unwrap()).unwrap(), &catalog);
        assert!(
            serde_json::to_string(&plan)
                .unwrap()
                .contains("VectorSearch"),
            "euclidean ASC KNN must reach the index"
        );
        let q = vec![1.0, 0.0, 0.0, 0.0];
        let got = titles(&run(&w, cypher, q.clone()).await);
        let live: Vec<(String, Vec<f32>)> = docs
            .iter()
            .map(|(t, _, e)| (t.to_string(), e.clone()))
            .collect();
        assert_eq!(got, exact_topk_l2(&live, &q, 3));
    }

    #[tokio::test]
    async fn query_nodes_procedure_serves_from_the_index() {
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("c", "Y", vec![0.0, 0.0, 1.0, 0.0]),
            ("e", "Y", vec![0.5, 0.5, 0.0, 0.0]),
        ];
        let w = build_index_metric("idx-qn", VectorMetric::Cosine, &docs).await;
        // Neo4j-style positional call; resolves `doc_emb` by name.
        let cypher = "CALL db.index.vector.queryNodes('doc_emb', 2, $q) \
             YIELD node, score RETURN node.title AS title";
        let got = titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await);
        // query ∥ x → a (cos 1.0) then e (cos ~0.707).
        assert_eq!(got, vec!["a".to_string(), "e".to_string()]);
    }

    #[tokio::test]
    async fn query_nodes_procedure_filter_serves_from_the_index() {
        // The same corpus, but a `filter: { kind: 'Y' }` in the optional 4th map.
        // Unfiltered, the top-2 for q∥x is [a, e] (both not all Y). Constrained to
        // kind Y, the typed `kind` posting list is passed into the vector index:
        // e (cos ~.707) then c (cos 0), dropping the higher-ranked a (kind X).
        // The filter is applied inside retrieval, NOT as a post-truncation of
        // an already-cut top-k.
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("c", "Y", vec![0.0, 0.0, 1.0, 0.0]),
            ("e", "Y", vec![0.5, 0.5, 0.0, 0.0]),
        ];
        let w = build_index_metric("idx-qn-filter", VectorMetric::Cosine, &docs).await;
        let cypher =
            "CALL db.index.vector.queryNodes('doc_emb', 2, $q, { filter: { kind: 'Y' } }) \
             YIELD node, score RETURN node.title AS title";
        let got = titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await);
        assert_eq!(got, vec!["e".to_string(), "c".to_string()]);
    }

    #[tokio::test]
    async fn search_vector_accepts_an_index_name_and_the_positional_form() {
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("c", "Y", vec![0.0, 0.0, 1.0, 0.0]),
            ("e", "Y", vec![0.5, 0.5, 0.0, 0.0]),
        ];
        let w = build_index_metric("idx-sv-forms", VectorMetric::Cosine, &docs).await;
        let q = vec![1.0, 0.0, 0.0, 0.0];
        let expected = titles(
            &run(
                &w,
                "CALL search.vector({label: 'Doc', property: 'embedding', query: $q, k: 2}) \
                 YIELD node RETURN node.title AS title",
                q.clone(),
            )
            .await,
        );
        assert_eq!(expected, vec!["a".to_string(), "e".to_string()]);
        for cypher in [
            "CALL search.vector({index: 'doc_emb', query: $q, k: 2}) \
             YIELD node RETURN node.title AS title",
            "CALL search.vector({index: 'doc_emb', label: 'Doc', property: 'embedding', \
             query: $q, k: 2}) YIELD node RETURN node.title AS title",
            "CALL search.vector('doc_emb', 2, $q) YIELD node RETURN node.title AS title",
            "CALL search.vector('doc_emb', 2, $q, {ef: 32}) YIELD * RETURN node.title AS title",
        ] {
            assert_eq!(
                titles(&run(&w, cypher, q.clone()).await),
                expected,
                "{cypher}"
            );
        }
        // The filtered forms agree with each other.
        let filtered = titles(
            &run(
                &w,
                "CALL search.vector({index: 'doc_emb', query: $q, k: 2, filter: {kind: 'Y'}}) \
                 YIELD node RETURN node.title AS title",
                q.clone(),
            )
            .await,
        );
        assert_eq!(filtered, vec!["e".to_string(), "c".to_string()]);
        assert_eq!(
            titles(
                &run(
                    &w,
                    "CALL search.vector('doc_emb', 2, $q, {filter: {kind: 'Y'}}) \
                     YIELD node RETURN node.title AS title",
                    q.clone(),
                )
                .await
            ),
            filtered
        );
    }

    #[tokio::test]
    async fn search_vector_errors_show_the_accepted_forms() {
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
        ];
        let w = build_index_metric("idx-sv-errors", VectorMetric::Cosine, &docs).await;
        let mut params = Params::new();
        params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0, 0.0]));
        for (cypher, expected) in [
            (
                "CALL search.vector({index: 'doc_emb', vector: $q, k: 2}) YIELD node RETURN node",
                "option `vector` (did you mean `query`?)",
            ),
            (
                "CALL search.vector({index: 'doc_emb', query: $q, top_k: 2}) YIELD node RETURN node",
                "option `top_k` (did you mean `k`?)",
            ),
            (
                "CALL search.vector({index: 'missing', query: $q}) YIELD node RETURN node",
                "no vector index named `missing` (vector indexes: doc_emb)",
            ),
            (
                "CALL search.vector({index: 'doc_emb', label: 'Other', query: $q}) \
                 YIELD node RETURN node",
                "which the `label` option contradicts",
            ),
            (
                "CALL search.vector({query: $q, k: 2}) YIELD node RETURN node",
                "search.vector({index: 'name', query: $vector, k: 10})",
            ),
            (
                "CALL search.vector('doc_emb', $q) YIELD node RETURN node",
                "search.vector('index name', 10, $vector",
            ),
            (
                "CALL search.vector('doc_emb', 2, $q, {filtre: {kind: 'Y'}}) \
                 YIELD node RETURN node",
                "does not recognise the option `filtre`",
            ),
            (
                "CALL search.vector('doc_emb', 'two', $q) YIELD node RETURN node",
                "the second argument (k) must be a non-negative integer",
            ),
            (
                "CALL search.vector() YIELD node RETURN node",
                "search.vector({label: 'L', property: 'p'",
            ),
        ] {
            let plan = lower(&parse(cypher).unwrap()).unwrap();
            let err = execute(&plan, &w.snapshot(), &params)
                .await
                .expect_err("an invalid search.vector call must fail");
            assert!(
                format!("{err:?}").contains(expected),
                "expected {expected:?} for {cypher}, got {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn query_nodes_rejects_extra_and_malformed_options() {
        let w = WriterSession::open(store(), paths("idx-qn-invalid-options"))
            .await
            .unwrap();
        let mut params = Params::new();
        params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0, 0.0]));
        for (cypher, expected) in [
            (
                "CALL db.index.vector.queryNodes('missing', 2, $q, 42) \
                 YIELD node RETURN node",
                "fourth argument must be a map",
            ),
            (
                "CALL db.index.vector.queryNodes('missing', 2, $q, {}, 42) \
                 YIELD node RETURN node",
                "queryNodes(indexName",
            ),
            (
                "CALL db.index.vector.queryNodes('missing', 2, $q, {ef: 'wide'}) \
                 YIELD node RETURN node",
                "option `ef` must be a non-negative integer",
            ),
        ] {
            let plan = lower(&parse(cypher).unwrap()).unwrap();
            let err = execute(&plan, &w.snapshot(), &params)
                .await
                .expect_err("invalid queryNodes arguments must fail before index lookup");
            assert!(
                format!("{err:?}").contains(expected),
                "expected {expected:?} for {cypher}, got {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn search_vector_procedure_prefilters_indexed_metadata_before_k() {
        // Twenty close, non-current documents dominate the unfiltered ranking.
        // The four current documents are farther from q, but `vigente` has a
        // typed BOOLEAN equality index, so compaction embeds an ordinal bitmap
        // in `.vg`; k=3 is counted among current members inside retrieval.
        let mut owned: Vec<(String, &'static str, Vec<f32>)> = Vec::new();
        for i in 0..20 {
            owned.push((format!("x{i}"), "X", vec![1.0, i as f32 * 0.001, 0.0, 0.0]));
        }
        for i in 0..4 {
            owned.push((
                format!("y{i}"),
                "Y",
                vec![0.2, 1.0 + i as f32 * 0.001, 0.0, 0.0],
            ));
        }
        let docs: Vec<(&str, &str, Vec<f32>)> = owned
            .iter()
            .map(|(title, kind, emb)| (title.as_str(), *kind, emb.clone()))
            .collect();
        let (mut w, _) = build_index("idx-search-proc-filter", &docs).await;
        // Keep the path assertion local to this test. A process-global search
        // counter is valid production telemetry, but tests in this binary run
        // concurrently and can legitimately advance it between two reads.
        // This malformed, eligible row is omitted by the vector build: native
        // retrieval succeeds without touching it, while an exact corpus scan
        // would reject the non-vector embedding.
        w.upsert_node(
            "Doc",
            NodeId::new(),
            &non_vector_canary("native-path-canary", "Y"),
        )
        .unwrap();
        w.flush(schema()).await.unwrap();
        w.compact_l0(&schema()).await.unwrap();
        let cypher = "CALL search.vector({ \
             label: 'Doc', property: 'embedding', query: $q, k: 3, \
             filter: { vigente: true } \
           }) YIELD node, score RETURN node.title AS title";
        let q = vec![1.0, 0.0, 0.0, 0.0];
        let eligible: Vec<(String, Vec<f32>)> = owned
            .iter()
            .filter(|(_, kind, _)| *kind == "Y")
            .map(|(title, _, emb)| (title.clone(), emb.clone()))
            .collect();
        // 3.8 (S8): `.vg` decides `vigente = true` natively, so the filter's
        // membership set (which only re-checked native hits) is not built:
        // no posting lookup at all.
        let equality_lookups = w.property_index_cache().equality_lookup_calls();
        let skipped = namidb_query::exec::vector_routes::membership_skipped_totals().0;
        let got = titles(&run(&w, cypher, q.clone()).await);
        assert_eq!(got, exact_topk(&eligible, &q, 3));
        assert_eq!(got.len(), 3, "selective metadata filter must still fill k");
        assert!(
            namidb_query::exec::vector_routes::membership_skipped_totals().0 > skipped,
            "a natively decided filter skips its membership set"
        );
        assert_eq!(
            w.property_index_cache().equality_lookup_calls(),
            equality_lookups,
            "native filtering opens no equality sidecar"
        );
        // With the skip off (3.7), the membership set (which sizes the first
        // round and filters the fresh delta) resolves through the equality
        // index: one posting lookup. It is kept across statements, so it is
        // looked up on the flushed corpus alone; that snapshot carries this
        // writer's lookup counters without its cache, so the lookup still
        // counts here. Native `.vg` filtering itself adds none.
        namidb_query::exec::vector_routes::set_switches_for_tests(Some(
            namidb_query::exec::vector_routes::all_but(&[
                namidb_query::exec::vector_routes::Switch::NativeSkipMembership,
            ]),
        ));
        let seeks = namidb_query::filter_membership_seeks().0;
        let got = titles(&run(&w, cypher, q.clone()).await);
        namidb_query::exec::vector_routes::set_switches_for_tests(None);
        assert_eq!(got, exact_topk(&eligible, &q, 3));
        assert!(
            namidb_query::filter_membership_seeks().0 > seeks,
            "the membership must resolve through the equality index"
        );
        assert_eq!(
            w.property_index_cache().equality_lookup_calls(),
            equality_lookups + 1,
            "v4 native filtering must not open equality sidecars beyond the membership's one lookup"
        );
    }

    #[tokio::test]
    async fn vector_filter_eq_list_stays_residual_not_membership() {
        // The low-level writer is intentionally schemaless: legacy/imported
        // data can carry a List under a property whose current declaration is
        // indexed String. `{eq: ['Y']}` means list equality, not `IN ('Y')`.
        // Native String postings omit the List row, so extracting an OR group
        // here would prove a false empty slice before the residual can match.
        let mut w = WriterSession::open(store(), paths("idx-filter-eq-list"))
            .await
            .unwrap();
        w.register_vector_index(
            VectorIndexDescriptor {
                name: "doc_emb".into(),
                label: "Doc".into(),
                property: "embedding".into(),
                dim: DIM,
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

        let mut list_props = BTreeMap::new();
        list_props.insert("title".into(), CoreValue::Str("list-kind".into()));
        list_props.insert(
            "kind".into(),
            CoreValue::List(vec![CoreValue::Str("Y".into())]),
        );
        list_props.insert("embedding".into(), CoreValue::Vec(vec![1.0, 0.0, 0.0, 0.0]));
        w.upsert_node(
            "Doc",
            NodeId::new(),
            &NodeWriteRecord {
                properties: list_props,
                schema_version: 1,
                ..Default::default()
            },
        )
        .unwrap();
        w.flush(schema()).await.unwrap();

        w.upsert_node(
            "Doc",
            NodeId::new(),
            &rec("scalar-kind", "X", vec![0.0, 1.0, 0.0, 0.0]),
        )
        .unwrap();
        w.flush(schema()).await.unwrap();
        w.compact_l0(&schema()).await.unwrap();

        let cypher = "CALL search.vector({ \
             label: 'Doc', property: 'embedding', query: $q, k: 1, \
             filter: { kind: { eq: ['Y'] } } \
           }) YIELD node, score RETURN node.title AS title";
        assert_eq!(
            titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await),
            vec!["list-kind".to_string()]
        );
    }

    #[tokio::test]
    async fn int8_quantized_index_reaches_index_and_ranks_correctly() {
        // An int8-quantized cosine index serves the same KNN (lossy but the
        // well-separated fixtures rank identically to f32/brute force).
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("c", "Y", vec![0.9, 0.1, 0.0, 0.0]),
            ("e", "Y", vec![0.0, 0.0, 1.0, 0.0]),
        ];
        let w = build_index_q(
            "idx-i8",
            VectorMetric::Cosine,
            VectorQuantization::Int8,
            &docs,
        )
        .await;
        let snap = w.snapshot();
        let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
        let cypher = "MATCH (d:Doc) RETURN d.title AS title, \
             cosine_similarity(d.embedding, $q) AS score ORDER BY score DESC LIMIT 2";
        let plan = optimize(lower(&parse(cypher).unwrap()).unwrap(), &catalog);
        assert!(
            serde_json::to_string(&plan)
                .unwrap()
                .contains("VectorSearch"),
            "int8 cosine KNN must reach the index"
        );
        let got = titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await);
        // query ∥ x → a closest, then c (≈x).
        assert_eq!(got, vec!["a".to_string(), "c".to_string()]);
    }

    #[tokio::test]
    async fn int8_index_serves_exact_scores_not_quantized_ones() {
        // `a`'s tiny second component quantizes with a ~60% relative error
        // (0.005 → code 1 → 0.00787), so the quantized cosine against a
        // y-axis query is ~0.00787 while the exact score is ~0.005. The index
        // must rescore candidates with the true f32 metric: the served score
        // equals the flat scan's to fp tolerance, and stays identical whether
        // the node lives in the index or the fresh delta.
        let docs = vec![
            ("a", "X", vec![1.0, 0.005, 0.0, 0.0]),
            ("b", "X", vec![0.0, 0.0, 1.0, 0.0]),
            ("c", "Y", vec![0.5, 0.5, 0.0, 0.0]),
        ];
        let w = build_index_q(
            "idx-i8-rescore",
            VectorMetric::Cosine,
            VectorQuantization::Int8,
            &docs,
        )
        .await;
        let snap = w.snapshot();
        let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
        let cypher = "MATCH (d:Doc) RETURN d.title AS title, \
             cosine_similarity(d.embedding, $q) AS score ORDER BY score DESC LIMIT 3";
        let plan = optimize(lower(&parse(cypher).unwrap()).unwrap(), &catalog);
        assert!(
            serde_json::to_string(&plan)
                .unwrap()
                .contains("VectorSearch"),
            "the scores must come from the index path, not a flat scan"
        );
        let rows = run(&w, cypher, vec![0.0, 1.0, 0.0, 0.0]).await;
        let a_score = rows
            .iter()
            .find(|r| matches!(r.get("title"), Some(RuntimeValue::String(t)) if t == "a"))
            .and_then(|r| match r.get("score") {
                Some(RuntimeValue::Float(s)) => Some(*s),
                _ => None,
            })
            .expect("`a` must be in the top-3");
        // Exact cosine of a=[1, 0.005, 0, 0] against q=[0, 1, 0, 0].
        let exact = 0.005f64 / (1.0f64 + 0.005 * 0.005).sqrt();
        assert!(
            (a_score - exact).abs() < 1e-6,
            "served score {a_score} must be the exact cosine {exact}, \
             not the quantized ~0.00787"
        );
    }

    // ── Zero-magnitude cosine semantics (issue h): index ≡ flat ≡ builtin ──

    #[tokio::test]
    async fn index_stored_zero_vector_absent_matches_flat() {
        // A stored all-zero vector makes cosine undefined → it must be ABSENT from
        // a KNN result on the index path, exactly as the flat scan drops it.
        let docs = vec![
            ("zero", "X", vec![0.0, 0.0, 0.0, 0.0]),
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("c", "Y", vec![0.9, 0.1, 0.0, 0.0]),
        ];
        let w = build_index_metric("idx-zero-stored", VectorMetric::Cosine, &docs).await;
        let cypher = "MATCH (d:Doc) RETURN d.title AS title, \
             cosine_similarity(d.embedding, $q) AS score ORDER BY score DESC LIMIT 3";
        let got = titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await);
        assert!(
            !got.contains(&"zero".to_string()),
            "all-zero stored vector must be dropped: {got:?}"
        );
        // The three nonzero docs in similarity order (b has cosine 0 but is a valid
        // nonzero vector, so it stays).
        assert_eq!(got, vec!["a".to_string(), "c".to_string(), "b".to_string()]);
    }

    #[tokio::test]
    async fn index_zero_query_returns_empty_matches_flat() {
        // A zero-magnitude QUERY makes cosine undefined for every candidate. The
        // flat scan returns []; the index rerank would otherwise return k rows
        // scored 0.0 — the zero-query guard makes the index agree (empty).
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("c", "Y", vec![0.9, 0.1, 0.0, 0.0]),
        ];
        let w = build_index_metric("idx-zero-query", VectorMetric::Cosine, &docs).await;
        let snap = w.snapshot();
        let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
        // ORDER BY form …
        let order = "MATCH (d:Doc) RETURN d.title AS title, \
             cosine_similarity(d.embedding, $q) AS score ORDER BY score DESC LIMIT 3";
        let plan = optimize(lower(&parse(order).unwrap()).unwrap(), &catalog);
        assert!(
            serde_json::to_string(&plan)
                .unwrap()
                .contains("VectorSearch"),
            "the empty result must come from the index path, not a flat scan"
        );
        assert!(
            titles(&run(&w, order, vec![0.0, 0.0, 0.0, 0.0]).await).is_empty(),
            "zero query → empty (ORDER BY form)"
        );
        // … and the explicit-threshold form the limitation calls out.
        let threshold = "MATCH (d:Doc) WHERE cosine_similarity(d.embedding, $q) >= 0.0 \
             RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 10";
        assert!(
            titles(&run(&w, threshold, vec![0.0, 0.0, 0.0, 0.0]).await).is_empty(),
            "zero query → empty (>= threshold form)"
        );
    }

    // ── Adaptive filtered-ANN widening (issue d) ─────────────────────────────

    #[tokio::test]
    async fn widening_serves_selective_filter_correctly() {
        // 95 "common" docs cluster tightly around the query (cosine ≈ 1) and 5
        // "rare" docs sit far away (cosine ≈ 0.3). For q∥x the index's first
        // over-fetched window (8·k) is ALL common docs — zero `rare` survivors —
        // so the widening loop must grow the fetch (round 2) to reach the rare
        // docs before the flat fallback. Either way the result must be the exact
        // top-k of the rare subset.
        let mut owned: Vec<(String, &'static str, Vec<f32>)> = Vec::new();
        for i in 0..95 {
            // Tiny per-doc perturbation off the x-axis keeps them distinct but all
            // near-parallel to q (high cosine).
            let p = (i as f32) * 1e-4;
            owned.push((format!("c{i}"), "common", vec![1.0, p, 0.0, 0.0]));
        }
        for i in 0..5 {
            let p = (i as f32) * 1e-3;
            owned.push((format!("r{i}"), "rare", vec![0.3, 0.95 + p, 0.0, 0.0]));
        }
        let docs: Vec<(&str, &str, Vec<f32>)> = owned
            .iter()
            .map(|(t, k, e)| (t.as_str(), *k, e.clone()))
            .collect();
        let w = build_index_metric("idx-widen", VectorMetric::Cosine, &docs).await;
        let cypher = "MATCH (d:Doc) WHERE d.kind = 'rare' \
             RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 3";
        let got = titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await);
        let live: Vec<(String, Vec<f32>)> = owned
            .iter()
            .filter(|(_, k, _)| *k == "rare")
            .map(|(t, _, e)| (t.clone(), e.clone()))
            .collect();
        assert_eq!(got, exact_topk(&live, &[1.0, 0.0, 0.0, 0.0], 3));
        assert!(
            got.iter().all(|t| t.starts_with('r')),
            "only rare docs: {got:?}"
        );
    }

    #[tokio::test]
    async fn exhaustive_native_filter_returns_exact_short_page_without_flat_scan() {
        // A filter that matches exactly ONE persisted vector with LIMIT 5. Once
        // the native posting returns its complete eligible cardinality, the short
        // page is already exact; scanning the label cannot add a second match.
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "Y", vec![0.9, 0.1, 0.0, 0.0]),
            ("c", "Y", vec![0.0, 1.0, 0.0, 0.0]),
            ("d", "Y", vec![0.0, 0.0, 1.0, 0.0]),
        ];
        let mut w = build_index_metric("idx-exact-short-filter", VectorMetric::Cosine, &docs).await;
        // This fresh, non-vector Y row is outside the filter. It is harmless to
        // the index+delta path but makes the old whole-label flat fallback error.
        w.upsert_node(
            "Doc",
            NodeId::new(),
            &non_vector_canary("flat-scan-canary", "Y"),
        )
        .unwrap();
        w.commit_batch().await.unwrap();
        let cypher = "MATCH (n:Doc) WHERE n.kind = 'X' \
             RETURN n.title AS title, cosine_similarity(n.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 5";
        let got = titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await);
        assert_eq!(got, vec!["a".to_string()]);
    }

    #[tokio::test]
    async fn k_above_vector_corpus_returns_exact_short_page_without_flat_scan() {
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "Y", vec![0.8, 0.2, 0.0, 0.0]),
            ("c", "Y", vec![0.0, 1.0, 0.0, 0.0]),
        ];
        let mut w = build_index_metric("idx-exact-short-corpus", VectorMetric::Cosine, &docs).await;
        w.upsert_node(
            "Doc",
            NodeId::new(),
            &non_vector_canary("flat-scan-canary", "Y"),
        )
        .unwrap();
        w.commit_batch().await.unwrap();

        let cypher = "CALL search.vector({ \
             label: 'Doc', property: 'embedding', query: $q, k: 10 \
           }) YIELD node, score RETURN node.title AS title";
        let got = titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await);
        let live: Vec<(String, Vec<f32>)> = docs
            .iter()
            .map(|(title, _, embedding)| (title.to_string(), embedding.clone()))
            .collect();
        assert_eq!(
            got,
            exact_topk(&live, &[1.0, 0.0, 0.0, 0.0], 10),
            "k above the decoded body cardinality returns every vector exactly"
        );
    }

    #[tokio::test]
    async fn exact_short_page_reconciles_fresh_delta_and_tombstone() {
        let docs = vec![
            ("old-best", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("survivor", "X", vec![0.8, 0.2, 0.0, 0.0]),
            ("other", "Y", vec![0.0, 1.0, 0.0, 0.0]),
        ];
        let (mut w, ids) = build_index("idx-exact-short-delta", &docs).await;

        // Suppress one persisted posting member and add a new matching vector in
        // the fresh overlay. Both must participate before the short-page proof.
        w.tombstone_node("Doc", ids["old-best"]).unwrap();
        w.upsert_node(
            "Doc",
            NodeId::new(),
            &rec("fresh-best", "X", vec![0.95, 0.05, 0.0, 0.0]),
        )
        .unwrap();
        w.upsert_node(
            "Doc",
            NodeId::new(),
            &non_vector_canary("flat-scan-canary", "Y"),
        )
        .unwrap();
        w.commit_batch().await.unwrap();

        let cypher = "CALL search.vector({ \
             label: 'Doc', property: 'embedding', query: $q, k: 10, \
             filter: { kind: 'X' } \
           }) YIELD node, score RETURN node.title AS title";
        assert_eq!(
            titles(&run(&w, cypher, vec![1.0, 0.0, 0.0, 0.0]).await),
            vec!["fresh-best".to_string(), "survivor".to_string()],
            "fresh vectors merge into rank order and tombstones suppress stale hits"
        );
    }

    // ── Natural-form beam width via `$__vector_ef` (issue e) ──────────────────

    #[tokio::test]
    async fn natural_form_filter_and_vector_ef_coexist() {
        // The natural/operator form is the only one with real filtered ANN, and it
        // now also honours a beam-width override via the reserved `$__vector_ef`
        // param — so filtered-ANN + tunable ef finally compose in one query.
        let docs = vec![
            ("a", "X", vec![1.0, 0.0, 0.0, 0.0]),
            ("b", "X", vec![0.0, 1.0, 0.0, 0.0]),
            ("c", "Y", vec![0.9, 0.1, 0.0, 0.0]),
            ("e", "Y", vec![0.0, 0.0, 1.0, 0.0]),
        ];
        let w = build_index_metric("idx-ef", VectorMetric::Cosine, &docs).await;
        let snap = w.snapshot();
        let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
        let cypher = "MATCH (d:Doc) WHERE d.kind = 'Y' \
             RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score \
             ORDER BY score DESC LIMIT 2";
        let plan = optimize(lower(&parse(cypher).unwrap()).unwrap(), &catalog);
        let plan_json = serde_json::to_string(&plan).unwrap();
        assert!(
            plan_json.contains("VectorSearch"),
            "filtered KNN must reach the index; plan={plan_json}"
        );
        let mut params = Params::new();
        params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0, 0.0]));
        params.insert("__vector_ef".into(), RuntimeValue::Integer(256));
        let rows = execute(&plan, &snap, &params).await.unwrap();
        // kind Y only → c (cos ≈ .994) then e (cos 0); the wide beam doesn't change
        // the (correct) ranking, it only raises recall.
        assert_eq!(titles(&rows), vec!["c".to_string(), "e".to_string()]);
    }

    /// Plan item 6 (25 TB readiness): REMOVE n:Doc must suppress a stale hit
    /// the persisted index still contains — first through the memtable-dirty
    /// overlay, then after the relabel itself is flushed. Both KNN forms are
    /// asserted so neither route can serve the relabeled document.
    #[tokio::test]
    async fn relabel_suppresses_persisted_vector_hits_pre_and_post_flush() {
        use namidb_query::execute_write;

        let (mut w, _ids) = build_index(
            "knn-relabel",
            &[
                ("target", "kind-a", vec![1.0, 0.0, 0.0, 0.0]),
                ("near", "kind-a", vec![0.9, 0.1, 0.0, 0.0]),
                ("far", "kind-a", vec![0.0, 1.0, 0.0, 0.0]),
                ("other", "kind-a", vec![0.0, 0.0, 1.0, 0.0]),
            ],
        )
        .await;
        let probe = vec![1.0, 0.0, 0.0, 0.0];
        let knn = "MATCH (d:Doc) RETURN d.title AS title, \
                   cosine_similarity(d.embedding, $q) AS score \
                   ORDER BY score DESC LIMIT 2";
        assert_eq!(
            titles(&run(&w, knn, probe.clone()).await),
            vec!["target".to_string(), "near".to_string()],
            "the persisted index serves the target before the relabel"
        );

        // REMOVE the label: the .vg still physically contains the vector, so
        // only the freshness overlay can hide it.
        let relabel =
            lower(&parse("MATCH (d:Doc {title: 'target'}) REMOVE d:Doc").unwrap()).unwrap();
        execute_write(&relabel, &mut w, &Params::new())
            .await
            .unwrap();
        assert_eq!(
            titles(&run(&w, knn, probe.clone()).await),
            vec!["near".to_string(), "far".to_string()],
            "the un-flushed relabel must already hide the target (dirty overlay)"
        );
        let rows = run(
            &w,
            "CALL search.vector({label: 'Doc', property: 'embedding', \
             query: $q, k: 2}) YIELD node, score \
             RETURN node.title AS title, score",
            probe.clone(),
        )
        .await;
        assert_eq!(
            titles(&rows),
            vec!["near".to_string(), "far".to_string()],
            "the procedure form must agree with the Cypher form pre-flush"
        );

        // Flush the relabel: whatever route now serves must still exclude it.
        w.flush(schema()).await.unwrap();
        assert_eq!(
            titles(&run(&w, knn, probe.clone()).await),
            vec!["near".to_string(), "far".to_string()],
            "the flushed relabel must keep the target suppressed"
        );
        let rows = run(
            &w,
            "CALL search.vector({label: 'Doc', property: 'embedding', \
             query: $q, k: 2}) YIELD node, score \
             RETURN node.title AS title, score",
            probe,
        )
        .await;
        assert_eq!(
            titles(&rows),
            vec!["near".to_string(), "far".to_string()],
            "the procedure form must agree with the Cypher form post-flush"
        );
    }

    /// Plan item 7 (25 TB readiness): non-finite vectors are typed errors at
    /// both doors. A NaN query raises the same error on the indexed and flat
    /// routes — never a silent O(corpus) downgrade with NaN ordering — and a
    /// NaN embedding is rejected at write time before it can poison distances.
    #[tokio::test]
    async fn non_finite_vectors_error_identically_on_both_routes() {
        use namidb_query::execute_write;

        let (w, _ids) = build_index(
            "knn-nan",
            &[
                ("a", "kind-a", vec![1.0, 0.0, 0.0, 0.0]),
                ("b", "kind-a", vec![0.0, 1.0, 0.0, 0.0]),
            ],
        )
        .await;
        async fn nan_query_error(w: &WriterSession) -> String {
            let snap = w.snapshot();
            let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
            let plan = optimize(
                lower(
                    &parse(
                        "CALL search.vector({label: 'Doc', property: 'embedding', \
                         query: $q, k: 2}) YIELD node, score \
                         RETURN node.title AS title",
                    )
                    .unwrap(),
                )
                .unwrap(),
                &catalog,
            );
            let mut params = Params::new();
            params.insert(
                "q".into(),
                RuntimeValue::Vector(vec![f32::NAN, 0.0, 0.0, 0.0]),
            );
            execute(&plan, &snap, &params)
                .await
                .unwrap_err()
                .to_string()
        }
        let indexed_error = nan_query_error(&w).await;
        assert!(
            indexed_error.contains("non-finite"),
            "indexed route must reject a NaN query: {indexed_error}"
        );

        // Same corpus without an index: identical error, not NaN ordering.
        let mut flat = WriterSession::open(store(), paths("knn-nan-flat"))
            .await
            .unwrap();
        flat.upsert_node(
            "Doc",
            NodeId::new(),
            &rec("a", "kind-a", vec![1.0, 0.0, 0.0, 0.0]),
        )
        .unwrap();
        flat.commit_batch().await.unwrap();
        let flat_error = nan_query_error(&flat).await;
        assert_eq!(
            indexed_error, flat_error,
            "both routes must raise the same typed error"
        );

        // Write door: a NaN embedding never enters an indexed label.
        let mut w = w;
        let write = lower(
            &parse("CREATE (:Doc {title: 'poison', kind: 'kind-a', embedding: $q})").unwrap(),
        )
        .unwrap();
        let mut params = Params::new();
        params.insert(
            "q".into(),
            RuntimeValue::Vector(vec![f32::NAN, 0.0, 0.0, 0.0]),
        );
        let error = execute_write(&write, &mut w, &params).await.unwrap_err();
        assert!(
            error.to_string().contains("non-finite"),
            "write path must reject a NaN embedding: {error}"
        );
    }

    /// Plan item 15: the ActiveSegments route is never ASSERTED at the query
    /// layer — result-parity tests pass identically on the flat fallback (the
    /// documented reachability trap). Every `search_lsm_read` coordinator
    /// invocation HEADs its `.slb` barrier exactly once and the flat scan pins
    /// nothing, so barrier pins are a query-observable witness of the native
    /// route.
    mod active_route_witness {
        use super::*;
        use object_store::path::Path;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct BarrierPinProbe {
            inner: Arc<dyn ObjectStore>,
            barrier_pins: AtomicUsize,
        }

        impl BarrierPinProbe {
            fn new() -> Self {
                Self {
                    inner: Arc::new(InMemory::new()),
                    barrier_pins: AtomicUsize::new(0),
                }
            }
            fn barrier_pins(&self) -> usize {
                self.barrier_pins.load(Ordering::SeqCst)
            }
        }

        impl std::fmt::Display for BarrierPinProbe {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "BarrierPinProbe({})", self.inner)
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for BarrierPinProbe {
            async fn put_opts(
                &self,
                location: &Path,
                payload: object_store::PutPayload,
                opts: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }
            async fn put_multipart_opts(
                &self,
                location: &Path,
                opts: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }
            async fn get_opts(
                &self,
                location: &Path,
                options: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                if options.head && location.as_ref().ends_with(".slb") {
                    self.barrier_pins.fetch_add(1, Ordering::SeqCst);
                }
                self.inner.get_opts(location, options).await
            }
            fn list(
                &self,
                prefix: Option<&Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }
            async fn list_with_delimiter(
                &self,
                prefix: Option<&Path>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }
            async fn copy_opts(
                &self,
                from: &Path,
                to: &Path,
                options: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }
            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    object_store::Result<object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
            {
                self.inner.delete_stream(locations)
            }
        }

        #[tokio::test]
        async fn cypher_knn_pins_the_active_generation_and_dirty_writes_unpin_it() {
            let probe = Arc::new(BarrierPinProbe::new());
            let store: Arc<dyn ObjectStore> = probe.clone();
            let mut w = WriterSession::open(store, paths("knn-active-witness"))
                .await
                .unwrap();
            w.register_vector_index(
                VectorIndexDescriptor {
                    name: "doc_emb".into(),
                    label: "Doc".into(),
                    property: "embedding".into(),
                    dim: DIM,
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
            for (title, kind, emb) in [
                ("target", "kind-a", vec![1.0, 0.0, 0.0, 0.0]),
                ("near", "kind-a", vec![0.9, 0.1, 0.0, 0.0]),
                ("far", "kind-a", vec![0.0, 1.0, 0.0, 0.0]),
            ] {
                w.upsert_node("Doc", NodeId::new(), &rec(title, kind, emb))
                    .unwrap();
            }
            w.flush(schema()).await.unwrap();
            w.compact_l0(&schema()).await.unwrap();

            let knn = "CALL search.vector({label: 'Doc', property: 'embedding', \
                   query: $q, k: 2}) YIELD node, score \
                   RETURN node.title AS title, score";
            let probe_vec = vec![1.0, 0.0, 0.0, 0.0];

            let before = probe.barrier_pins();
            let rows = run(&w, knn, probe_vec.clone()).await;
            assert_eq!(
                titles(&rows),
                vec!["target".to_string(), "near".to_string()]
            );
            assert!(
                probe.barrier_pins() > before,
                "a clean snapshot must serve KNN through the ACTIVE generation \
             (the coordinator pins its .slb); zero pins means the flat \
             fallback answered and this test proved nothing"
            );

            // A dirty vector write flips the freshness gate. The coordinator may
            // still pin its barrier while deciding, so the pin count is not the
            // witness here — freshness is: the persisted index has never seen
            // `fresh`, so only the exact overlay route can return it as top-1.
            w.upsert_node(
                "Doc",
                NodeId::new(),
                &rec("fresh", "kind-a", vec![0.0, 0.0, 0.0, 1.0]),
            )
            .unwrap();
            w.commit_batch().await.unwrap();
            let rows = run(&w, knn, vec![0.0, 0.0, 0.0, 1.0]).await;
            assert_eq!(
                titles(&rows)[0],
                "fresh",
                "a dirty memtable must serve through the freshness-exact route \
             (the persisted index cannot know this document)"
            );
        }
    }
}

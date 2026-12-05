//! End-to-end hybrid search: `CALL search.hybrid({...})` fuses a dense (vector
//! KNN) and a sparse (BM25) retrieval with Reciprocal Rank Fusion (default) or a
//! weighted-linear blend. Also covers the `search.vector` and Neo4j-compatible
//! `db.index.vector.queryNodes` procedures. These run the flat-scan path (no
//! index required), which is freshness-equivalent to the indexed path.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

use namidb_query::{execute, lower, parse, Params, RuntimeValue};

fn store() -> Arc<dyn ObjectStore> {
    Arc::new(InMemory::new())
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

/// Seed three `:Doc` nodes, each with a `title`, a `body` (BM25 corpus) and a
/// 3-D `embedding` (vector corpus).
async fn seed(name: &str) -> WriterSession {
    let mut writer = WriterSession::open(store(), paths(name)).await.unwrap();
    let docs: [(&str, &str, Vec<f32>); 3] = [
        ("alpha", "quantum physics lecture", vec![1.0, 0.0, 0.0]),
        ("beta", "italian pasta recipe", vec![0.0, 1.0, 0.0]),
        ("gamma", "quantum pasta experiment", vec![0.8, 0.2, 0.0]),
    ];
    for (title, body, emb) in docs {
        let mut p = BTreeMap::new();
        p.insert("title".into(), CoreValue::Str(title.into()));
        p.insert("body".into(), CoreValue::Str(body.into()));
        p.insert("embedding".into(), CoreValue::Vec(emb));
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

/// Titles in result order (rows project `node.title AS title`).
fn titles(rows: &[namidb_query::Row]) -> Vec<String> {
    rows.iter()
        .filter_map(|r| match r.get("title") {
            Some(RuntimeValue::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect()
}

async fn run(w: &WriterSession, cypher: &str, q: Vec<f32>) -> Vec<namidb_query::Row> {
    let snap = w.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(q));
    execute(&plan, &snap, &params).await.unwrap()
}

#[tokio::test]
async fn hybrid_rrf_rewards_documents_strong_in_both_legs() {
    let w = seed("hybrid-rrf").await;
    // Query: text "quantum", vector along x. `alpha` is the top of both legs;
    // `gamma` is second in both; `beta` is only weakly in the vector leg and
    // absent from the text leg. RRF should rank alpha > gamma > beta.
    let cypher = "CALL search.hybrid({ \
         label: 'Doc', \
         query_text: 'quantum', text_property: 'body', \
         query_vector: $q, vector_property: 'embedding', \
         k: 3 \
       }) YIELD node, score RETURN node.title AS title, score";
    let rows = run(&w, cypher, vec![1.0, 0.0, 0.0]).await;
    assert_eq!(
        titles(&rows),
        vec!["alpha".to_string(), "gamma".to_string(), "beta".to_string()],
        "RRF fused order"
    );
    // Scores are non-increasing.
    let scores: Vec<f64> = rows
        .iter()
        .filter_map(|r| match r.get("score") {
            Some(RuntimeValue::Float(f)) => Some(*f),
            _ => None,
        })
        .collect();
    assert!(scores.windows(2).all(|w| w[0] >= w[1] - 1e-9), "{scores:?}");
}

#[tokio::test]
async fn hybrid_dense_only_equals_vector_ranking() {
    let w = seed("hybrid-dense").await;
    // Dense leg only (no query_text) → identical to a pure vector KNN.
    let hybrid = "CALL search.hybrid({ label: 'Doc', \
         query_vector: $q, vector_property: 'embedding', k: 3 }) \
         YIELD node, score RETURN node.title AS title, score";
    let vector = "CALL search.vector({ label: 'Doc', property: 'embedding', \
         query: $q, k: 3 }) YIELD node, score RETURN node.title AS title, score";
    let h = titles(&run(&w, hybrid, vec![1.0, 0.0, 0.0]).await);
    let v = titles(&run(&w, vector, vec![1.0, 0.0, 0.0]).await);
    assert_eq!(h, v, "dense-only hybrid must equal search.vector");
    assert_eq!(
        h,
        vec!["alpha".to_string(), "gamma".to_string(), "beta".to_string()]
    );
}

#[tokio::test]
async fn hybrid_sparse_only_returns_only_text_matches() {
    let w = seed("hybrid-sparse").await;
    // Sparse leg only ("quantum") → alpha and gamma match; beta does not appear.
    let cypher = "CALL search.hybrid({ label: 'Doc', \
         query_text: 'quantum', text_property: 'body', k: 3 }) \
         YIELD node, score RETURN node.title AS title, score";
    let got = titles(&run(&w, cypher, vec![]).await);
    assert!(got.contains(&"alpha".to_string()) && got.contains(&"gamma".to_string()));
    assert!(
        !got.contains(&"beta".to_string()),
        "beta has no query term: {got:?}"
    );
}

#[tokio::test]
async fn hybrid_linear_fusion_runs_and_orders() {
    let w = seed("hybrid-linear").await;
    let cypher = "CALL search.hybrid({ label: 'Doc', \
         query_text: 'quantum', text_property: 'body', \
         query_vector: $q, vector_property: 'embedding', \
         fusion: 'linear', alpha: 0.5, k: 3 }) \
         YIELD node, score RETURN node.title AS title, score";
    let got = titles(&run(&w, cypher, vec![1.0, 0.0, 0.0]).await);
    // alpha is best in both legs → it wins under any sensible weighting.
    assert_eq!(got.first(), Some(&"alpha".to_string()), "{got:?}");
}

#[tokio::test]
async fn hybrid_requires_at_least_one_leg() {
    let w = seed("hybrid-empty").await;
    let snap = w.snapshot();
    let plan = lower(
        &parse("CALL search.hybrid({ label: 'Doc', k: 3 }) YIELD node, score RETURN node").unwrap(),
    )
    .unwrap();
    let err = execute(&plan, &snap, &Params::new()).await;
    assert!(err.is_err(), "hybrid with no legs configured must error");
}

// ── Procedure `filter` (issue c): index-side filtering, not post-truncation ──

#[tokio::test]
async fn vector_procedure_filter_overfetches_not_post_truncates() {
    let w = seed("vec-filter-overfetch").await;
    // q = x-axis ⇒ vector rank is alpha (1,0,0) > gamma (.8,.2,0) > beta (0,1,0).
    // Ask for k=1 but constrain to `beta`, the FARTHEST doc. A naive post-filter
    // over the k=1 top-list would take alpha, then drop it → 0 rows. The
    // over-fetch path must instead surface beta. This is the whole point of (c).
    let cypher = "CALL search.vector({ label: 'Doc', property: 'embedding', \
         query: $q, k: 1, filter: { title: 'beta' } }) \
         YIELD node, score RETURN node.title AS title";
    let got = titles(&run(&w, cypher, vec![1.0, 0.0, 0.0]).await);
    assert_eq!(
        got,
        vec!["beta".to_string()],
        "k=1 + filter must over-fetch, not post-truncate to zero"
    );
}

#[tokio::test]
async fn vector_procedure_filter_equality_and_in() {
    let w = seed("vec-filter-shapes").await;
    // Equality: only gamma, regardless of its vector rank.
    let eq = "CALL search.vector({ label: 'Doc', property: 'embedding', \
         query: $q, k: 3, filter: { title: 'gamma' } }) \
         YIELD node, score RETURN node.title AS title";
    assert_eq!(
        titles(&run(&w, eq, vec![1.0, 0.0, 0.0]).await),
        vec!["gamma".to_string()]
    );
    // List value ⇒ IN: alpha + beta, in vector-rank order — gamma is excluded
    // even though it out-ranks beta by similarity.
    let isin = "CALL search.vector({ label: 'Doc', property: 'embedding', \
         query: $q, k: 3, filter: { title: ['alpha', 'beta'] } }) \
         YIELD node, score RETURN node.title AS title";
    assert_eq!(
        titles(&run(&w, isin, vec![1.0, 0.0, 0.0]).await),
        vec!["alpha".to_string(), "beta".to_string()],
        "IN filter keeps the lower-ranked beta and drops the higher-ranked gamma"
    );
}

#[tokio::test]
async fn hybrid_filter_applies_to_both_legs() {
    let w = seed("hybrid-filter").await;
    // Both legs active, but constrained to `gamma`. The dense leg filters via
    // over-fetch; the sparse ("quantum") leg also surfaces alpha, which the
    // fused-output filter must drop.
    let cypher = "CALL search.hybrid({ label: 'Doc', \
         query_text: 'quantum', text_property: 'body', \
         query_vector: $q, vector_property: 'embedding', \
         k: 3, filter: { title: 'gamma' } }) \
         YIELD node, score RETURN node.title AS title";
    assert_eq!(
        titles(&run(&w, cypher, vec![1.0, 0.0, 0.0]).await),
        vec!["gamma".to_string()],
        "filter drops non-matching nodes from both legs"
    );
}

#[tokio::test]
async fn vector_procedure_filter_in_inline() {
    // `in` is a reserved word, but a map key can only be a name, so the
    // explicit operator is written inline without backticks.
    let w = seed("vec-filter-inline-in").await;
    let cypher = "CALL search.vector({ label: 'Doc', property: 'embedding', \
         query: $q, k: 3, filter: { title: { in: ['alpha', 'gamma'] } } }) \
         YIELD node, score RETURN node.title AS title";
    assert_eq!(
        titles(&run(&w, cypher, vec![1.0, 0.0, 0.0]).await),
        vec!["alpha".to_string(), "gamma".to_string()]
    );
}

#[tokio::test]
async fn vector_procedure_filter_in_via_param_map() {
    // The same operator from a $param, whose map keys are plain strings.
    let w = seed("vec-filter-param-in").await;
    let cypher = "CALL search.vector({ label: 'Doc', property: 'embedding', \
         query: $q, k: 3, filter: $f }) \
         YIELD node, score RETURN node.title AS title";
    let snap = w.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0]));
    // filter: { title: { in: ['alpha', 'gamma'] } }
    let mut inmap = BTreeMap::new();
    inmap.insert(
        "in".to_string(),
        RuntimeValue::List(vec![
            RuntimeValue::String("alpha".into()),
            RuntimeValue::String("gamma".into()),
        ]),
    );
    let mut filter = BTreeMap::new();
    filter.insert("title".to_string(), RuntimeValue::Map(inmap));
    params.insert("f".into(), RuntimeValue::Map(filter));
    let rows = execute(&plan, &snap, &params).await.unwrap();
    assert_eq!(
        titles(&rows),
        vec!["alpha".to_string(), "gamma".to_string()]
    );
}

#[tokio::test]
async fn vector_procedure_filter_null_value_rejected() {
    // `filter: { k: null }` would 3VL-match nothing silently; it must be rejected.
    let w = seed("vec-filter-null").await;
    let snap = w.snapshot();
    let plan = lower(
        &parse(
            "CALL search.vector({ label: 'Doc', property: 'embedding', query: $q, k: 3, \
             filter: { title: null } }) YIELD node, score RETURN node",
        )
        .unwrap(),
    )
    .unwrap();
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0]));
    let err = execute(&plan, &snap, &params).await;
    assert!(err.is_err(), "a null filter value must be rejected");
}

#[tokio::test]
async fn hybrid_sparse_filter_does_not_starve_past_k_sparse() {
    // 520 `other`-tenant docs with a high-tf body rank above one `target` doc
    // whose tf=1 is diluted by length. This deliberately places the only valid
    // hit past the old fixed `k * 512` post-filter window. Adaptive refill must
    // either reach it or take the exact filtered fallback; returning zero is
    // never acceptable while a matching document exists.
    let mut writer = WriterSession::open(store(), paths("hybrid-starve"))
        .await
        .unwrap();
    for i in 0..520 {
        let mut p = BTreeMap::new();
        p.insert("title".into(), CoreValue::Str(format!("other{i}")));
        p.insert("tenant".into(), CoreValue::Str("other".into()));
        p.insert(
            "body".into(),
            CoreValue::Str("alpha alpha alpha alpha".into()),
        );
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
    let mut tp = BTreeMap::new();
    tp.insert("title".into(), CoreValue::Str("target".into()));
    tp.insert("tenant".into(), CoreValue::Str("acme".into()));
    // tf=1 for "alpha", padded with non-matching terms so length normalization
    // pushes it below every high-tf `other` doc.
    tp.insert(
        "body".into(),
        CoreValue::Str("alpha w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11".into()),
    );
    writer
        .upsert_node(
            "Doc",
            NodeId::new(),
            &NodeWriteRecord {
                properties: tp,
                schema_version: 1,
                ..Default::default()
            },
        )
        .unwrap();
    writer.commit_batch().await.unwrap();

    let cypher = "CALL search.hybrid({ label: 'Doc', \
         query_text: 'alpha', text_property: 'body', \
         k: 1, filter: { tenant: 'acme' } }) \
         YIELD node, score RETURN node.title AS title";
    let got = titles(&run(&writer, cypher, vec![]).await);
    assert_eq!(
        got,
        vec!["target".to_string()],
        "the filter-matching doc beyond k_sparse must not be starved"
    );
}

#[tokio::test]
async fn vector_procedure_filter_unknown_operator_errors() {
    let w = seed("vec-filter-bad").await;
    let snap = w.snapshot();
    let plan = lower(
        &parse(
            "CALL search.vector({ label: 'Doc', property: 'embedding', query: $q, k: 3, \
             filter: { title: { wat: 'x' } } }) YIELD node, score RETURN node",
        )
        .unwrap(),
    )
    .unwrap();
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0]));
    let err = execute(&plan, &snap, &params).await;
    assert!(err.is_err(), "an unknown filter operator must be rejected");
}

#[tokio::test]
async fn hybrid_rejects_alpha_out_of_range() {
    let w = seed("hybrid-alpha").await;
    let snap = w.snapshot();
    let plan = lower(
        &parse(
            "CALL search.hybrid({ label: 'Doc', query_text: 'quantum', text_property: 'body', \
             fusion: 'linear', alpha: 1.5, k: 3 }) YIELD node, score RETURN node",
        )
        .unwrap(),
    )
    .unwrap();
    assert!(
        execute(&plan, &snap, &Params::new()).await.is_err(),
        "alpha outside [0,1] must error"
    );
}

async fn hybrid_error(w: &WriterSession, options: &str) -> String {
    let snap = w.snapshot();
    let plan = lower(
        &parse(&format!(
            "CALL search.hybrid({{ label: 'Doc', query_text: 'quantum', text_property: 'body', \
             query_vector: $q, vector_property: 'embedding', k: 3, {options} }}) \
             YIELD node, score RETURN node"
        ))
        .unwrap(),
    )
    .unwrap();
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::Vector(vec![1.0, 0.0, 0.0]));
    match execute(&plan, &snap, &params).await {
        Ok(rows) => panic!("`{options}` must be rejected, got {} rows", rows.len()),
        Err(error) => error.to_string(),
    }
}

#[tokio::test]
async fn hybrid_rejects_inconsistent_fusion_options() {
    let w = seed("hybrid-fusion-options").await;
    let error = hybrid_error(&w, "fusion: 'rrf', alpha: 0.3").await;
    assert!(
        error.contains("alpha") && error.contains("linear"),
        "alpha with RRF must name the linear form: {error}"
    );
    let error = hybrid_error(&w, "fusion: 'linear', rrf_k: 10").await;
    assert!(error.contains("rrf_k"), "{error}");
    let error = hybrid_error(&w, "fusion: 'weighted'").await;
    assert!(
        error.contains("'rrf' or 'linear'"),
        "an unknown fusion names the valid forms: {error}"
    );
    let error = hybrid_error(&w, "fusion: 1").await;
    assert!(error.contains("fusion"), "{error}");
    let error = hybrid_error(&w, "alpha: -0.1").await;
    assert!(error.contains("[0, 1]"), "{error}");
}

#[tokio::test]
async fn hybrid_alpha_alone_selects_linear_fusion() {
    let w = seed("hybrid-alpha-implies-linear").await;
    let call = |options: &str| {
        format!(
            "CALL search.hybrid({{ label: 'Doc', query_text: 'quantum', text_property: 'body', \
             query_vector: $q, vector_property: 'embedding', k: 3, {options} }}) \
             YIELD node, score RETURN node.title AS title, score"
        )
    };
    let scores = |rows: Vec<namidb_query::Row>| -> Vec<(String, u64)> {
        rows.iter()
            .map(|row| match (row.get("title"), row.get("score")) {
                (Some(RuntimeValue::String(t)), Some(RuntimeValue::Float(s))) => {
                    (t.clone(), s.to_bits())
                }
                other => panic!("unexpected row {other:?}"),
            })
            .collect()
    };
    let q = vec![0.6, 0.8, 0.0];
    let implied = scores(run(&w, &call("alpha: 0.9"), q.clone()).await);
    let explicit = scores(run(&w, &call("fusion: 'linear', alpha: 0.9"), q.clone()).await);
    let rrf = scores(run(&w, &call("fusion: 'rrf'"), q.clone()).await);
    assert_eq!(implied, explicit);
    assert_ne!(implied, rrf, "linear scores are not reciprocal ranks");
    // Linear scores are weighted min-max normalised leg scores: each lies in
    // [0, 1] and the dense leg's best hit carries at least alpha.
    assert!(implied
        .iter()
        .all(|(_, bits)| (0.0..=1.0).contains(&f64::from_bits(*bits))));
    assert!(f64::from_bits(implied[0].1) >= 0.9);
}

#[tokio::test]
async fn hybrid_rejects_partial_dense_leg() {
    let w = seed("hybrid-partial").await;
    let snap = w.snapshot();
    // query_vector without vector_property → error, not a silently-disabled leg.
    let plan = lower(
        &parse(
            "CALL search.hybrid({ label: 'Doc', query_vector: [1.0, 0.0, 0.0], k: 3 }) \
             YIELD node, score RETURN node",
        )
        .unwrap(),
    )
    .unwrap();
    assert!(execute(&plan, &snap, &Params::new()).await.is_err());
}

#[tokio::test]
async fn search_vector_procedure_ranks_by_closeness() {
    let w = seed("vec-proc").await;
    let cypher = "CALL search.vector({ label: 'Doc', property: 'embedding', \
         query: $q, k: 2 }) YIELD node, score RETURN node.title AS title";
    let got = titles(&run(&w, cypher, vec![0.0, 1.0, 0.0]).await);
    // Query along y → beta closest, then gamma.
    assert_eq!(got, vec!["beta".to_string(), "gamma".to_string()]);
}

#[cfg(feature = "text-index")]
mod indexed_sparse_filter {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, MutexGuard};

    use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use namidb_storage::manifest::{ManifestStore, TextIndexDescriptor};
    use namidb_storage::memtable::{MemKey, MemOp, Memtable};
    use namidb_storage::text::parse_query;
    use namidb_storage::{compact_l0_to_l1, flush, SessionCaches, WriterFence, WriterSession};
    use object_store::path::Path;
    use object_store::ObjectStoreExt;

    use super::*;

    const INDEX_NAME: &str = "doc_ft";
    const CAP_ENV: &str = "NAMIDB_HYBRID_TEXT_FILTER_CANDIDATE_CAP";
    const SELECTIVE_CAP_ENV: &str = "NAMIDB_HYBRID_TEXT_FILTER_SELECTIVE_CAP";

    /// These tests change the process-global candidate cap. Keep their complete
    /// async execution under one lock so each query sees the intended value.
    static CAP_ENV_LOCK: Mutex<()> = Mutex::new(());

    struct CapEnvGuard {
        previous: Option<String>,
        previous_selective: Option<String>,
        _lock: MutexGuard<'static, ()>,
    }

    impl CapEnvGuard {
        /// Widening-discipline tests: the selective route (which scores a
        /// small filter-admitted set directly) is disabled so they keep
        /// exercising the ranked-prefix widening they assert.
        fn set(value: usize) -> Self {
            Self::with_selective(value, 0)
        }

        fn with_selective(value: usize, selective: usize) -> Self {
            let lock = CAP_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let previous = std::env::var(CAP_ENV).ok();
            let previous_selective = std::env::var(SELECTIVE_CAP_ENV).ok();
            std::env::set_var(CAP_ENV, value.to_string());
            std::env::set_var(SELECTIVE_CAP_ENV, selective.to_string());
            // 3.6 c-v2: the member mask would answer these filters before
            // any widening round; the tests that want it turn it back on.
            namidb_storage::search_tiers::set_text_member_mask_for_tests(Some(false));
            Self {
                previous,
                previous_selective,
                _lock: lock,
            }
        }

        fn update(&self, value: usize) {
            std::env::set_var(CAP_ENV, value.to_string());
        }
    }

    impl Drop for CapEnvGuard {
        fn drop(&mut self) {
            namidb_storage::search_tiers::set_text_member_mask_for_tests(None);
            match &self.previous {
                Some(value) => std::env::set_var(CAP_ENV, value),
                None => std::env::remove_var(CAP_ENV),
            }
            match &self.previous_selective {
                Some(value) => std::env::set_var(SELECTIVE_CAP_ENV, value),
                None => std::env::remove_var(SELECTIVE_CAP_ENV),
            }
        }
    }

    /// Counts generation-barrier pins, which make the indexed route
    /// observable without relying on execution time or on a corpus scan
    /// returning a different logical answer.
    #[derive(Debug)]
    struct TextGetProbe {
        inner: Arc<dyn ObjectStore>,
        /// Generation-barrier pins. Every `search_lsm_read` coordinator
        /// invocation pins its `.slb` barrier exactly once via `store.head()`,
        /// so this counts query-side probes on the NATIVE route only — a flat
        /// fallback pins no barrier, and HEADs bypass the range cache, making
        /// the count deterministic.
        barrier_pins: AtomicUsize,
    }

    impl TextGetProbe {
        fn new() -> Self {
            // Probes are counted by their barrier HEADs; the engine otherwise
            // stats a create-only barrier once per process.
            namidb_storage::range_cache::disable_create_only_head_cache_for_tests();
            Self {
                inner: Arc::new(InMemory::new()),
                barrier_pins: AtomicUsize::new(0),
            }
        }

        fn barrier_pins(&self) -> usize {
            self.barrier_pins.load(Ordering::SeqCst)
        }
    }

    impl std::fmt::Display for TextGetProbe {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "TextGetProbe({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for TextGetProbe {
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

    /// Build two node L0s, compact the complete corpus into one authoritative
    /// `.ft`, then reopen without caches so each text-index probe is observable.
    async fn indexed_corpus(
        name: &str,
        docs: &[(&str, &str, &str)],
    ) -> (WriterSession, BTreeMap<String, NodeId>, Arc<TextGetProbe>) {
        indexed_corpus_with(name, docs, false).await
    }

    /// `tenant_indexed` marks `tenant` as an indexed property, which makes
    /// `text_native_filter_properties` include it and the FT4 segments
    /// advertise it — the precondition for native filter-group serving.
    async fn indexed_corpus_with(
        name: &str,
        docs: &[(&str, &str, &str)],
        tenant_indexed: bool,
    ) -> (WriterSession, BTreeMap<String, NodeId>, Arc<TextGetProbe>) {
        let probe = Arc::new(TextGetProbe::new());
        let store: Arc<dyn ObjectStore> = probe.clone();
        let namespace_paths = paths(name);
        let manifest_store = ManifestStore::new(store.clone(), namespace_paths.clone());
        let mut current = manifest_store
            .bootstrap(uuid::Uuid::now_v7())
            .await
            .unwrap();
        let label_id = current.manifest_mut().label_dict.intern("Doc");
        current
            .manifest_mut()
            .text_indexes
            .push(TextIndexDescriptor::new(
                INDEX_NAME.into(),
                "Doc".into(),
                vec!["body".into()],
            ));
        let schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![
                    PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                    PropertyDef::new("tenant", DataType::Utf8, true)
                        .unwrap()
                        .with_indexed(tenant_indexed),
                    PropertyDef::new("title", DataType::Utf8, true).unwrap(),
                    // Numeric filter target: numeric equality is never
                    // extracted into native filter groups, so `filter:
                    // { rank: N }` routes through the plain text_search the
                    // fixture serves natively — exercising the walker's
                    // residual-widening discipline on the native route.
                    PropertyDef::new("rank", DataType::Int64, true).unwrap(),
                ],
            })
            .unwrap()
            .build();
        let fence = WriterFence::new(current.manifest.epoch);
        let mut ids = BTreeMap::new();
        let mut lsn = 0u64;
        let chunk_size = docs.len().div_ceil(2).max(1);
        for chunk in docs.chunks(chunk_size) {
            let mut memtable = Memtable::new();
            for &(title, tenant, body) in chunk {
                let id = NodeId::new();
                ids.insert(title.to_string(), id);
                let mut properties = BTreeMap::new();
                properties.insert("title".into(), CoreValue::Str(title.into()));
                properties.insert("tenant".into(), CoreValue::Str(tenant.into()));
                properties.insert(
                    "rank".into(),
                    CoreValue::I64(if tenant == "acme" { 7 } else { 0 }),
                );
                properties.insert("body".into(), CoreValue::Str(body.into()));
                let record = NodeWriteRecord {
                    properties,
                    schema_version: 1,
                    labels: vec![label_id.0],
                };
                lsn += 1;
                memtable.apply(
                    MemKey::Node { id },
                    lsn,
                    MemOp::Upsert(record.encode().unwrap()),
                );
            }
            current = flush(
                &manifest_store,
                &fence,
                &current,
                &memtable.freeze(),
                schema.clone(),
            )
            .await
            .unwrap()
            .committed;
        }
        compact_l0_to_l1(&manifest_store, &fence, &current, &schema)
            .await
            .unwrap();

        let writer = WriterSession::open_with_caches(store, namespace_paths, SessionCaches::none())
            .await
            .unwrap();
        (writer, ids, probe)
    }

    async fn authoritative_hits(
        writer: &WriterSession,
        query: &str,
        k: usize,
    ) -> Vec<(NodeId, f64)> {
        writer
            .snapshot()
            .text_search(INDEX_NAME, "Doc", &parse_query(query), Some(k))
            .await
            .unwrap()
            .expect("the compacted .ft must be authoritative")
    }

    fn other_docs(count: usize) -> Vec<(String, String, String)> {
        (0..count)
            .map(|index| {
                (
                    format!("other-{index:02}"),
                    "other".to_string(),
                    "alpha alpha alpha alpha".to_string(),
                )
            })
            .collect()
    }

    fn borrowed_docs(docs: &[(String, String, String)]) -> Vec<(&str, &str, &str)> {
        docs.iter()
            .map(|(title, tenant, body)| (title.as_str(), tenant.as_str(), body.as_str()))
            .collect()
    }

    #[tokio::test]
    async fn hybrid_filtered_bm25_authoritative_ft_widens_without_starvation() {
        let _cap = CapEnvGuard::set(64);
        let mut docs = other_docs(16);
        docs.push((
            "target".into(),
            "acme".into(),
            "alpha w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11".into(),
        ));
        let borrowed = borrowed_docs(&docs);
        let (writer, ids, probe) = indexed_corpus("hybrid-ft-widen", &borrowed).await;

        let pins_before = probe.barrier_pins();
        let initial = authoritative_hits(&writer, "alpha", 8).await;
        assert_eq!(
            probe.barrier_pins() - pins_before,
            1,
            "one authoritative probe pins the generation barrier exactly once"
        );
        assert_eq!(initial.len(), 8);
        assert!(
            initial.iter().all(|(id, _)| *id != ids["target"]),
            "the matching tenant must sit beyond the initial indexed prefix"
        );
        let widened = authoritative_hits(&writer, "alpha", 32).await;
        assert!(
            widened.iter().any(|(id, _)| *id == ids["target"]),
            "the second authoritative prefix must expose the target"
        );

        let before = probe.barrier_pins();
        let rows = run(
            &writer,
            "CALL search.hybrid({ label: 'Doc', query_text: 'alpha', \
             text_property: 'body', k: 1, k_sparse: 1, \
             filter: { rank: 7 } }) \
             YIELD node, score RETURN node.title AS title, score",
            vec![],
        )
        .await;
        assert_eq!(titles(&rows), vec!["target".to_string()]);
        // Barrier pins count coordinator invocations exactly and only on the
        // native route (a flat fallback pins no barrier). The filter's
        // membership (1 of 17 documents) sizes the first fetch at
        // ceil(1.5 * 17) = 26, past the target's rank, so a single probe
        // finds it: no blind fetch=8 round followed by a widened one.
        assert_eq!(
            probe.barrier_pins() - before,
            1,
            "a membership-sized first round must reach the target in one probe"
        );
    }

    #[tokio::test]
    async fn hybrid_filtered_bm25_authoritative_ft_returns_exact_short_page() {
        let _cap = CapEnvGuard::set(64);
        let mut docs = other_docs(10);
        docs.push((
            "eligible-a".into(),
            "acme".into(),
            "alpha a1 a2 a3 a4 a5 a6".into(),
        ));
        docs.push((
            "eligible-b".into(),
            "acme".into(),
            "alpha b1 b2 b3 b4 b5 b6 b7 b8 b9 b10".into(),
        ));
        let borrowed = borrowed_docs(&docs);
        let (writer, _, probe) = indexed_corpus("hybrid-ft-short", &borrowed).await;
        let pins_before = probe.barrier_pins();
        assert_eq!(
            authoritative_hits(&writer, "alpha", 40).await.len(),
            docs.len(),
            "fetch=40 proves the authoritative matching corpus is exhausted"
        );
        assert_eq!(
            probe.barrier_pins() - pins_before,
            1,
            "one authoritative probe pins the generation barrier exactly once"
        );

        let before = probe.barrier_pins();
        let rows = run(
            &writer,
            "CALL search.hybrid({ label: 'Doc', query_text: 'alpha', \
             text_property: 'body', k: 5, k_sparse: 5, \
             filter: { rank: 7 } }) \
             YIELD node, score RETURN node.title AS title, score",
            vec![],
        )
        .await;
        assert_eq!(
            titles(&rows),
            vec!["eligible-a".to_string(), "eligible-b".to_string()]
        );
        assert_eq!(
            probe.barrier_pins() - before,
            1,
            "an exhausted generation returns the exact <k page without \
             another probe"
        );
    }

    #[tokio::test]
    async fn hybrid_filtered_bm25_candidate_cap_falls_back_with_result_parity() {
        let cap = CapEnvGuard::set(64);
        let mut docs = other_docs(16);
        docs.extend([
            (
                "eligible-a".into(),
                "acme".into(),
                "alpha a1 a2 a3 a4 a5".into(),
            ),
            (
                "eligible-b".into(),
                "acme".into(),
                "alpha b1 b2 b3 b4 b5 b6 b7".into(),
            ),
            (
                "eligible-c".into(),
                "acme".into(),
                "alpha c1 c2 c3 c4 c5 c6 c7 c8 c9".into(),
            ),
        ]);
        let borrowed = borrowed_docs(&docs);
        let (writer, ids, probe) = indexed_corpus("hybrid-ft-cap", &borrowed).await;
        let pins_before = probe.barrier_pins();
        let top_eight = authoritative_hits(&writer, "alpha", 8).await;
        assert_eq!(
            probe.barrier_pins() - pins_before,
            1,
            "one authoritative probe pins the generation barrier exactly once"
        );
        assert!(
            ["eligible-a", "eligible-b", "eligible-c"]
                .iter()
                .all(|title| top_eight.iter().all(|(id, _)| *id != ids[*title])),
            "cap=8 must end before every eligible document"
        );
        let cypher = "CALL search.hybrid({ label: 'Doc', query_text: 'alpha', \
             text_property: 'body', k: 3, k_sparse: 3, \
             filter: { rank: 7 } }) \
             YIELD node, score RETURN node.title AS title, score";

        let indexed_before = probe.barrier_pins();
        let indexed = run(&writer, cypher, vec![]).await;
        assert_eq!(
            probe.barrier_pins() - indexed_before,
            1,
            "the uncapped authoritative route exhausts this corpus in one probe"
        );

        cap.update(8);
        let capped_before = probe.barrier_pins();
        let fallbacks_before = namidb_query::exec::vector_routes::thread_counts();
        let capped = run(&writer, cypher, vec![]).await;
        assert_eq!(
            probe.barrier_pins() - capped_before,
            1,
            "the capped route consults the initial authoritative prefix \
             exactly once before the exact fallback"
        );
        assert_eq!(
            namidb_query::exec::vector_routes::thread_counts()
                .since(&fallbacks_before)
                .text_fallback(namidb_query::exec::vector_routes::TextFallback::CandidateCap),
            1,
            "the candidate-cap fallback is counted"
        );
        assert_eq!(
            titles(&capped),
            titles(&indexed),
            "reaching the candidate cap must fall back without changing recall or rank"
        );
        assert_eq!(
            titles(&capped),
            vec![
                "eligible-a".to_string(),
                "eligible-b".to_string(),
                "eligible-c".to_string()
            ]
        );
    }

    /// A capped ranking that holds too few members scores the filter's
    /// members exactly (a small share of the label) instead of scanning the
    /// label: the same rows and scores as the uncapped ranking and as the
    /// exact scan.
    #[tokio::test]
    async fn hybrid_filtered_bm25_capped_prefix_scores_the_members_exactly() {
        use namidb_query::exec::vector_routes::{
            all_but, set_switches_for_tests, thread_counts, Switch, TextFallback,
        };
        // Selective route on but below the member count (3), so the
        // widening rounds run and reach the cap.
        let cap = CapEnvGuard::with_selective(64, 1);
        let mut docs = other_docs(16);
        docs.extend([
            (
                "eligible-a".into(),
                "acme".into(),
                "alpha a1 a2 a3 a4 a5".into(),
            ),
            (
                "eligible-b".into(),
                "acme".into(),
                "alpha b1 b2 b3 b4 b5 b6 b7".into(),
            ),
            (
                "eligible-c".into(),
                "acme".into(),
                "alpha c1 c2 c3 c4 c5 c6 c7 c8 c9".into(),
            ),
        ]);
        let borrowed = borrowed_docs(&docs);
        let (writer, _ids, _probe) = indexed_corpus("hybrid-ft-member-score", &borrowed).await;
        let cypher = "CALL search.hybrid({ label: 'Doc', query_text: 'alpha', \
             text_property: 'body', k: 3, k_sparse: 3, \
             filter: { rank: 7 } }) \
             YIELD node, score RETURN node.title AS title, score";
        let uncapped = run(&writer, cypher, vec![]).await;

        cap.update(8);
        let before = thread_counts();
        let scored = run(&writer, cypher, vec![]).await;
        let took = thread_counts().since(&before);
        assert_eq!(
            took.text_fallback(TextFallback::MemberScored),
            1,
            "{took:?}"
        );
        assert_eq!(
            took.text_fallback(TextFallback::CandidateCap),
            0,
            "{took:?}"
        );

        set_switches_for_tests(Some(all_but(&[Switch::TextMemberScore])));
        let before = thread_counts();
        let scanned = run(&writer, cypher, vec![]).await;
        let took = thread_counts().since(&before);
        set_switches_for_tests(None);
        assert_eq!(
            took.text_fallback(TextFallback::CandidateCap),
            1,
            "{took:?}"
        );

        let rows = |rows: &[namidb_query::Row]| -> Vec<(String, f64)> {
            rows.iter()
                .map(|row| {
                    let title = match row.get("title") {
                        Some(RuntimeValue::String(title)) => title.clone(),
                        other => panic!("title: {other:?}"),
                    };
                    let score = match row.get("score") {
                        Some(RuntimeValue::Float(score)) => *score,
                        other => panic!("score: {other:?}"),
                    };
                    (title, score)
                })
                .collect()
        };
        assert_eq!(
            rows(&scored),
            rows(&scanned),
            "member scoring == exact scan"
        );
        assert_eq!(
            rows(&scored),
            rows(&uncapped),
            "member scoring == uncapped ranking"
        );
        assert_eq!(
            titles(&scored),
            vec![
                "eligible-a".to_string(),
                "eligible-b".to_string(),
                "eligible-c".to_string()
            ]
        );
    }

    fn member_mask_cypher(k: usize) -> String {
        format!(
            "CALL search.hybrid({{ label: 'Doc', query_text: 'alpha', \
             text_property: 'body', k: {k}, k_sparse: {k}, \
             filter: {{ rank: 7 }} }}) \
             YIELD node, score RETURN node.title AS title, score"
        )
    }

    /// `member_mask_cypher(k)` with the member mask switched on. `serves`:
    /// whether the generation can take the mask (every non-empty segment
    /// FT4). When it can, the mask answers (route and served counter move);
    /// when it cannot, it declines, counted, and leaves the widening routes
    /// to answer. Either way the caller compares the rows with the widening
    /// routes'.
    async fn mask_on(writer: &WriterSession, k: usize, serves: bool) -> Vec<namidb_query::Row> {
        use namidb_query::exec::vector_routes::{thread_counts, TextFallback};
        use namidb_storage::search_tiers;
        search_tiers::set_text_member_mask_for_tests(Some(true));
        let before = thread_counts();
        let served_before = search_tiers::thread_counts().1;
        let declined_before = search_tiers::counters().text_member_mask_declined;
        let rows = run(writer, &member_mask_cypher(k), vec![]).await;
        let took = thread_counts().since(&before);
        search_tiers::set_text_member_mask_for_tests(Some(false));
        if serves {
            assert_eq!(took.text_fallback(TextFallback::MemberMask), 1, "{took:?}");
            assert!(
                search_tiers::thread_counts().1 > served_before,
                "k={k}: served"
            );
        } else {
            assert_eq!(took.text_fallback(TextFallback::MemberMask), 0, "{took:?}");
            assert_eq!(search_tiers::thread_counts().1, served_before);
            assert!(search_tiers::counters().text_member_mask_declined > declined_before);
        }
        rows
    }

    /// The same search with the member mask off (the widening routes).
    async fn widened(writer: &WriterSession, k: usize) -> Vec<namidb_query::Row> {
        run(writer, &member_mask_cypher(k), vec![]).await
    }

    /// Title and score of every row, in order.
    fn title_scores(rows: &[namidb_query::Row]) -> Vec<(String, f64)> {
        rows.iter()
            .map(|row| {
                let title = match row.get("title") {
                    Some(RuntimeValue::String(title)) => title.clone(),
                    other => panic!("title: {other:?}"),
                };
                let score = match row.get("score") {
                    Some(RuntimeValue::Float(score)) => *score,
                    other => panic!("score: {other:?}"),
                };
                (title, score)
            })
            .collect()
    }

    /// 3.6 c-v2 (E): on an FT4-only generation the member mask answers the
    /// filtered BM25 leg, and the rows and scores equal the widening routes'
    /// (uncapped, capped with member scoring, capped with the exact scan),
    /// also after unflushed writes add, remove and re-score members. (The
    /// declining path on an FT3 base is covered against the flat oracle in
    /// `search_fresh_merge_parity`.)
    #[tokio::test]
    async fn hybrid_filtered_bm25_member_mask_serves_ft4_without_changing_rows() {
        use namidb_query::exec::vector_routes::{all_but, set_switches_for_tests, Switch};
        let cap = CapEnvGuard::with_selective(64, 0);
        let mut docs = other_docs(16);
        docs.extend([
            (
                "eligible-a".into(),
                "acme".into(),
                "alpha a1 a2 a3 a4 a5".into(),
            ),
            (
                "eligible-b".into(),
                "acme".into(),
                "alpha b1 b2 b3 b4 b5 b6 b7".into(),
            ),
            (
                "eligible-c".into(),
                "acme".into(),
                "alpha c1 c2 c3 c4 c5 c6 c7 c8 c9".into(),
            ),
            ("eligible-d".into(), "acme".into(), "beta d1".into()),
        ]);
        let borrowed = borrowed_docs(&docs);
        let (mut writer, ids, _probe) = indexed_corpus("hybrid-ft-member-mask", &borrowed).await;
        let ft4_only = writer
            .snapshot()
            .manifest()
            .manifest
            .search_lsm
            .iter()
            .find(|state| state.index_name == INDEX_NAME)
            .is_some_and(|state| {
                state.segments.iter().all(|segment| {
                    segment.format == namidb_storage::search_lsm::SearchSegmentFormat::TextV4
                })
            });
        // The compacted fixture is an FT4-only generation (the merged 3.6
        // compaction writes FT4), so the mask must serve it; a generation
        // with an FT3 base declines (covered with the flat oracle in
        // `search_fresh_merge_parity`, layout LoneV3Base).
        assert!(ft4_only, "this fixture is an FT4-only generation");
        for k in [1usize, 2, 3, 4, 10] {
            cap.update(64);
            let uncapped = widened(&writer, k).await;
            cap.update(8);
            let scored = widened(&writer, k).await;
            set_switches_for_tests(Some(all_but(&[Switch::TextMemberScore])));
            let scanned = widened(&writer, k).await;
            set_switches_for_tests(None);
            // The mask needs no candidates; under a candidate cap below `k`
            // the leg takes the CandidateCap route before any index read.
            cap.update(64);
            let mask = mask_on(&writer, k, ft4_only).await;
            assert_eq!(title_scores(&mask), title_scores(&uncapped), "k={k}");
            assert_eq!(title_scores(&mask), title_scores(&scored), "k={k}");
            assert_eq!(title_scores(&mask), title_scores(&scanned), "k={k}");
        }
        assert_eq!(
            titles(&mask_on(&writer, 3, ft4_only).await),
            ["eligible-a", "eligible-b", "eligible-c"]
        );

        // Unflushed writes: a new member, a document that becomes one, a
        // member that leaves, a member whose text changes.
        let upsert =
            |writer: &mut WriterSession, id: NodeId, title: &str, rank: i64, body: &str| {
                let mut properties = BTreeMap::new();
                properties.insert("title".into(), CoreValue::Str(title.into()));
                properties.insert("tenant".into(), CoreValue::Str("acme".into()));
                properties.insert("rank".into(), CoreValue::I64(rank));
                properties.insert("body".into(), CoreValue::Str(body.into()));
                writer
                    .upsert_node(
                        "Doc",
                        id,
                        &NodeWriteRecord {
                            properties,
                            schema_version: 1,
                            ..Default::default()
                        },
                    )
                    .unwrap();
            };
        upsert(&mut writer, NodeId::new(), "fresh-e", 7, "alpha e1 e2");
        upsert(
            &mut writer,
            ids["other-03"],
            "other-03",
            7,
            "alpha alpha alpha alpha",
        );
        upsert(
            &mut writer,
            ids["eligible-a"],
            "eligible-a",
            0,
            "alpha a1 a2 a3 a4 a5",
        );
        upsert(
            &mut writer,
            ids["eligible-d"],
            "eligible-d",
            7,
            "alpha alpha d1",
        );
        // Committed, not flushed: the rows live in the memtable, past the
        // FT4 segments (a read sees committed state only).
        writer.commit_batch().await.unwrap();
        cap.update(64);
        for k in [1usize, 2, 3, 5, 10] {
            let uncapped = widened(&writer, k).await;
            let mask = mask_on(&writer, k, ft4_only).await;
            assert_eq!(title_scores(&mask), title_scores(&uncapped), "fresh k={k}");
        }
        let top = titles(&mask_on(&writer, 10, ft4_only).await);
        assert!(top.contains(&"fresh-e".to_string()), "{top:?}");
        assert!(top.contains(&"other-03".to_string()), "{top:?}");
        assert!(!top.contains(&"eligible-a".to_string()), "{top:?}");
        assert_eq!(top.len(), 5, "{top:?}");
    }

    /// The member-scored route has an absolute bound: a member set larger
    /// than `NAMIDB_TEXT_FILTER_MEMBER_SCORE_MAX_IDS` (point lookups of whole
    /// nodes) keeps the two-pass scan, with the same rows.
    #[tokio::test]
    async fn hybrid_filtered_bm25_member_score_is_bounded_by_its_id_cap() {
        use namidb_query::exec::vector_routes::{thread_counts, TextFallback};
        const MAX_IDS_ENV: &str = "NAMIDB_TEXT_FILTER_MEMBER_SCORE_MAX_IDS";
        let cap = CapEnvGuard::with_selective(64, 1);
        let mut docs = other_docs(16);
        docs.extend([
            ("eligible-a".into(), "acme".into(), "alpha a1 a2 a3".into()),
            (
                "eligible-b".into(),
                "acme".into(),
                "alpha b1 b2 b3 b4".into(),
            ),
            (
                "eligible-c".into(),
                "acme".into(),
                "alpha c1 c2 c3 c4 c5".into(),
            ),
        ]);
        let borrowed = borrowed_docs(&docs);
        let (writer, _ids, _probe) = indexed_corpus("hybrid-ft-member-cap", &borrowed).await;
        let cypher = "CALL search.hybrid({ label: 'Doc', query_text: 'alpha', \
             text_property: 'body', k: 3, k_sparse: 3, \
             filter: { rank: 7 } }) \
             YIELD node, score RETURN node.title AS title, score";
        let uncapped = run(&writer, cypher, vec![]).await;
        cap.update(8);
        // Three members, at most two scored by lookups: the scan answers.
        std::env::set_var(MAX_IDS_ENV, "2");
        let before = thread_counts();
        let scanned = run(&writer, cypher, vec![]).await;
        let took = thread_counts().since(&before);
        std::env::remove_var(MAX_IDS_ENV);
        assert_eq!(
            took.text_fallback(TextFallback::MemberScored),
            0,
            "{took:?}"
        );
        assert_eq!(
            took.text_fallback(TextFallback::CandidateCap),
            1,
            "{took:?}"
        );
        assert_eq!(titles(&scanned), titles(&uncapped));
        // Under the bound (the default) the members are scored.
        let before = thread_counts();
        let scored = run(&writer, cypher, vec![]).await;
        let took = thread_counts().since(&before);
        assert_eq!(
            took.text_fallback(TextFallback::MemberScored),
            1,
            "{took:?}"
        );
        assert_eq!(titles(&scored), titles(&uncapped));
    }

    /// Native filter-group serving: with `tenant` schema-indexed, the FT4
    /// segments advertise the property and the coordinator applies the
    /// equality at the postings level — one probe finds what the residual
    /// route needs a widening round for. Pins the equality-group fast path
    /// distinctly from the residual-widening discipline above.
    #[tokio::test]
    async fn hybrid_filtered_bm25_equality_group_served_natively() {
        let _cap = CapEnvGuard::set(64);
        let mut docs = other_docs(16);
        docs.push((
            "target".into(),
            "acme".into(),
            "alpha w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11".into(),
        ));
        let borrowed = borrowed_docs(&docs);
        let (writer, ids, probe) =
            indexed_corpus_with("hybrid-ft-native-group", &borrowed, true).await;

        let initial = authoritative_hits(&writer, "alpha", 8).await;
        assert!(
            initial.iter().all(|(id, _)| *id != ids["target"]),
            "the matching tenant must sit beyond the unfiltered top-8"
        );

        let before = probe.barrier_pins();
        let rows = run(
            &writer,
            "CALL search.hybrid({ label: 'Doc', query_text: 'alpha', \
             text_property: 'body', k: 1, k_sparse: 1, \
             filter: { tenant: 'acme' } }) \
             YIELD node, score RETURN node.title AS title, score",
            vec![],
        )
        .await;
        assert_eq!(titles(&rows), vec!["target".to_string()]);
        assert_eq!(
            probe.barrier_pins() - before,
            1,
            "postings-level native filtering finds the target in one probe, \
             where the residual route needs a widening round"
        );
    }

    /// The group-refusal twin: with `tenant` NOT schema-indexed the
    /// coordinator refuses the postings-level filter route. Refusal must
    /// downgrade to the plain native route with the equality applied
    /// residually — not surrender the whole query to the flat scorer, which
    /// pins no barrier and pays O(corpus) on every call.
    #[tokio::test]
    async fn hybrid_filtered_bm25_unindexed_group_retries_plain_native_route() {
        let _cap = CapEnvGuard::set(64);
        let mut docs = other_docs(16);
        docs.push((
            "target".into(),
            "acme".into(),
            "alpha w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11".into(),
        ));
        let borrowed = borrowed_docs(&docs);
        let (writer, ids, probe) =
            indexed_corpus_with("hybrid-ft-refused-group", &borrowed, false).await;

        let initial = authoritative_hits(&writer, "alpha", 8).await;
        assert!(
            initial.iter().all(|(id, _)| *id != ids["target"]),
            "the matching tenant must sit beyond the unfiltered top-8"
        );

        let before = probe.barrier_pins();
        let rows = run(
            &writer,
            "CALL search.hybrid({ label: 'Doc', query_text: 'alpha', \
             text_property: 'body', k: 1, k_sparse: 1, \
             filter: { tenant: 'acme' } }) \
             YIELD node, score RETURN node.title AS title, score",
            vec![],
        )
        .await;
        assert_eq!(titles(&rows), vec!["target".to_string()]);
        assert!(
            probe.barrier_pins() - before >= 2,
            "a refused filter group must retry the plain native route (one \
             pin per widening round); a flat-scan surrender pins nothing"
        );
    }

    #[tokio::test]
    async fn hybrid_filtered_bm25_merges_unflushed_documents_into_the_ft() {
        let _cap = CapEnvGuard::set(64);
        let docs = vec![
            ("old-a", "other", "alpha alpha"),
            ("old-b", "other", "alpha beta"),
        ];
        let (mut writer, _, probe) = indexed_corpus("hybrid-ft-stale", &docs).await;
        assert_eq!(authoritative_hits(&writer, "alpha", 8).await.len(), 2);

        let mut properties = BTreeMap::new();
        properties.insert("title".into(), CoreValue::Str("fresh".into()));
        properties.insert("tenant".into(), CoreValue::Str("acme".into()));
        properties.insert("body".into(), CoreValue::Str("zebra".into()));
        let fresh = NodeId::new();
        writer
            .upsert_node(
                "Doc",
                fresh,
                &NodeWriteRecord {
                    properties,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        writer.commit_batch().await.unwrap();
        // The persisted .ft does not hold the unflushed document; the read
        // merges it instead of serving the index alone.
        let hits = writer
            .snapshot()
            .text_search(INDEX_NAME, "Doc", &parse_query("zebra"), Some(8))
            .await
            .unwrap()
            .expect("the unflushed document is merged into the .ft read");
        assert_eq!(
            hits.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![fresh]
        );

        let before = probe.barrier_pins();
        let rows = run(
            &writer,
            "CALL search.hybrid({ label: 'Doc', query_text: 'zebra', \
             text_property: 'body', k: 1, k_sparse: 1, \
             filter: { tenant: 'acme' } }) \
             YIELD node, score RETURN node.title AS title",
            vec![],
        )
        .await;
        assert_eq!(titles(&rows), vec!["fresh".to_string()]);
        assert!(
            probe.barrier_pins() > before,
            "the filtered text leg is served by the index, not the flat scan"
        );
    }

    #[tokio::test]
    async fn hybrid_filtered_bm25_corrupt_or_missing_ft_uses_exact_fallback() {
        let _cap = CapEnvGuard::set(64);
        let mut docs = other_docs(12);
        docs.push((
            "target".into(),
            "acme".into(),
            "alpha w1 w2 w3 w4 w5 w6 w7 w8".into(),
        ));
        let borrowed = borrowed_docs(&docs);
        let (writer, _, probe) = indexed_corpus("hybrid-ft-missing", &borrowed).await;
        assert_eq!(
            authoritative_hits(&writer, "alpha", 32).await.len(),
            docs.len(),
            "sanity: the authoritative .ft initially serves the whole corpus"
        );

        let relative = writer
            .snapshot()
            .manifest()
            .manifest
            .ssts
            .iter()
            .find(|descriptor| descriptor.kind == namidb_storage::manifest::SstKind::TextIndex)
            .expect("compaction builds .ft")
            .path
            .clone();
        let absolute = Path::from(format!(
            "{}/{}",
            paths("hybrid-ft-missing").namespace_prefix().as_ref(),
            relative
        ));
        let cypher = "CALL search.hybrid({ label: 'Doc', query_text: 'alpha', \
             text_property: 'body', k: 1, k_sparse: 1, \
             filter: { tenant: 'acme' } }) \
             YIELD node, score RETURN node.title AS title";

        probe
            .inner
            .put(
                &absolute,
                object_store::PutPayload::from_static(b"NAMIFT02corrupt"),
            )
            .await
            .unwrap();
        assert_eq!(
            titles(&run(&writer, cypher, vec![]).await),
            vec!["target".to_string()],
            "an undecodable .ft must flat-score the filtered corpus"
        );

        probe.inner.delete(&absolute).await.unwrap();
        assert_eq!(
            titles(&run(&writer, cypher, vec![]).await),
            vec!["target".to_string()],
            "a swept .ft must use the same exact filtered fallback"
        );
    }

    /// Rows `(title, score bits)` of a procedure call, for exact parity.
    async fn titled_scores(writer: &WriterSession, cypher: &str) -> Vec<(String, u64)> {
        run(writer, cypher, vec![])
            .await
            .iter()
            .map(|row| {
                let title = match row.get("title") {
                    Some(RuntimeValue::String(title)) => title.clone(),
                    other => panic!("title missing: {other:?}"),
                };
                let score = match row.get("score") {
                    Some(RuntimeValue::Float(score)) => score.to_bits(),
                    other => panic!("score missing: {other:?}"),
                };
                (title, score)
            })
            .collect()
    }

    /// A corpus where the filtered tenant is rare and its documents rank far
    /// below the unfiltered top-k, with varied lengths and term frequencies
    /// so any statistics drift would change the scores.
    fn selective_docs() -> Vec<(String, String, String)> {
        let mut docs = other_docs(40);
        for index in 0..6 {
            let filler = (0..index * 3)
                .map(|word| format!("f{word}"))
                .collect::<Vec<_>>()
                .join(" ");
            let repeats = vec!["alpha"; index % 3 + 1].join(" ");
            docs.push((
                format!("acme-{index}"),
                "acme".into(),
                format!("{repeats} beta{index} {filler} gamma"),
            ));
        }
        docs
    }

    #[tokio::test]
    async fn filtered_bm25_selective_route_matches_the_exact_scan() {
        let docs = selective_docs();
        let borrowed = borrowed_docs(&docs);
        let (writer, _, probe) = indexed_corpus("bm25-selective", &borrowed).await;
        // Equality on a property the index cannot filter natively, a
        // residual (numeric) filter, a prefix query and a phrase query.
        let calls = [
            "CALL search.bm25({ label: 'Doc', query: 'alpha gamma', text_property: 'body', \
             k: 4, filter: { tenant: 'acme' } }) YIELD node, score \
             RETURN node.title AS title, score",
            "CALL search.bm25({ label: 'Doc', query: 'alpha gamma', text_property: 'body', \
             k: 4, filter: { rank: 7 } }) YIELD node, score \
             RETURN node.title AS title, score",
            "CALL search.bm25({ label: 'Doc', query: 'alpha bet*', text_property: 'body', \
             k: 10, filter: { tenant: 'acme' } }) YIELD node, score \
             RETURN node.title AS title, score",
            "CALL search.bm25({ label: 'Doc', query: '\"alpha beta2\" gamma', \
             text_property: 'body', k: 10, filter: { tenant: 'acme' } }) \
             YIELD node, score RETURN node.title AS title, score",
            "CALL search.hybrid({ label: 'Doc', query_text: 'alpha gamma', \
             text_property: 'body', k: 3, filter: { tenant: 'acme' } }) \
             YIELD node, score RETURN node.title AS title, score",
        ];
        for call in calls {
            let selective = {
                let _cap = CapEnvGuard::with_selective(64, 4096);
                let before = probe.barrier_pins();
                let rows = titled_scores(&writer, call).await;
                // One statistics read, plus (for a String equality) the
                // native filter-group attempt the coordinator refuses on an
                // unindexed property. No widening rounds.
                let pins = probe.barrier_pins() - before;
                assert!(
                    (1..=2).contains(&pins),
                    "the selective route must not widen ({pins} pins): {call}"
                );
                rows
            };
            // Candidate cap 0 forces the exact two-pass corpus scan.
            let exact = {
                let _cap = CapEnvGuard::with_selective(0, 0);
                titled_scores(&writer, call).await
            };
            assert!(!exact.is_empty(), "the fixture must match: {call}");
            assert!(
                exact.iter().all(|(title, _)| title.starts_with("acme-")),
                "{exact:?}"
            );
            assert_eq!(selective, exact, "{call}");
        }
    }

    #[tokio::test]
    async fn filtered_bm25_selective_route_skips_the_widening_rounds() {
        let docs = selective_docs();
        let borrowed = borrowed_docs(&docs);
        let (writer, _, probe) = indexed_corpus("bm25-selective-rounds", &borrowed).await;
        // Every `other` document outranks every `acme` one for `alpha`. A
        // blind ranked prefix would have to widen past the first 40 hits;
        // the filter's membership sizes the first round instead.
        let call = "CALL search.bm25({ label: 'Doc', query: 'alpha', text_property: 'body', \
             k: 4, filter: { tenant: 'acme' } }) YIELD node, score \
             RETURN node.title AS title, score";
        let (widened, widening_pins) = {
            let _cap = CapEnvGuard::with_selective(4096, 0);
            let before = probe.barrier_pins();
            let rows = titled_scores(&writer, call).await;
            (rows, probe.barrier_pins() - before)
        };
        let (selective, selective_pins) = {
            let _cap = CapEnvGuard::with_selective(4096, 4096);
            let before = probe.barrier_pins();
            let rows = titled_scores(&writer, call).await;
            (rows, probe.barrier_pins() - before)
        };
        assert_eq!(selective.len(), 4);
        assert_eq!(selective, widened);
        assert!(
            widening_pins <= 2,
            "the membership-sized ranked prefix needs no widening rounds \
             ({widening_pins} pins)"
        );
        assert!(
            selective_pins <= 2,
            "a refused native group plus one statistics read, no widening \
             ({selective_pins} pins)"
        );
    }

    #[tokio::test]
    async fn filtered_bm25_selective_route_respects_the_cap() {
        let docs = selective_docs();
        let borrowed = borrowed_docs(&docs);
        let (writer, _, _) = indexed_corpus("bm25-selective-cap", &borrowed).await;
        let call = "CALL search.bm25({ label: 'Doc', query: 'alpha', text_property: 'body', \
             k: 3, filter: { tenant: 'acme' } }) YIELD node, score \
             RETURN node.title AS title, score";
        // Six admitted nodes exceed a cap of five: the widening route answers,
        // with the same rows.
        let widened = {
            let _cap = CapEnvGuard::with_selective(64, 5);
            titled_scores(&writer, call).await
        };
        let selective = {
            let _cap = CapEnvGuard::with_selective(64, 6);
            titled_scores(&writer, call).await
        };
        assert_eq!(widened.len(), 3);
        assert_eq!(widened, selective);
    }
}

/// Node ids and scores in result order (rows `RETURN node, score`).
fn ids_scores(rows: &[namidb_query::Row]) -> Vec<(NodeId, f64)> {
    rows.iter()
        .filter_map(|r| match (r.get("node"), r.get("score")) {
            (Some(RuntimeValue::Node(n)), Some(RuntimeValue::Float(s))) => Some((n.id, *s)),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn hybrid_hydrates_the_fused_ranking_of_its_legs() {
    // Enough documents that the fused top-k mixes dense-only, sparse-only and
    // shared hits, so hydration covers ids the dense leg never loaded. The
    // result must be exactly the RRF of the two legs run on their own, in rank
    // order, with every node hydrated.
    let mut writer = WriterSession::open(store(), paths("hybrid-hydrate"))
        .await
        .unwrap();
    for i in 0..60u32 {
        let mut p = BTreeMap::new();
        p.insert("title".into(), CoreValue::Str(format!("doc{i}")));
        let body = if i % 3 == 0 {
            format!("quantum notes {i} quantum")
        } else {
            format!("pasta notes {i}")
        };
        p.insert("body".into(), CoreValue::Str(body));
        let a = i as f32 / 60.0;
        p.insert("embedding".into(), CoreValue::Vec(vec![1.0 - a, a, 0.1]));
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

    let k = 25;
    let q = vec![0.2, 0.8, 0.1];
    // The default RRF depth is max(k, 40) per leg; an explicit `depth`
    // overrides it. Each must hydrate exactly the fused ranking of legs
    // fetched at that depth.
    for (depth, option) in [
        (k.max(40), String::new()),
        (k * 8, format!(", depth: {}", k * 8)),
    ] {
        let dense = ids_scores(
            &run(
                &writer,
                &format!(
                    "CALL search.vector({{label: 'Doc', property: 'embedding', query: $q, k: {depth}}}) \
                     YIELD node, score RETURN node, score"
                ),
                q.clone(),
            )
            .await,
        );
        let sparse = ids_scores(
            &run(
                &writer,
                &format!(
                    "CALL search.bm25({{label: 'Doc', text_properties: ['body'], query: 'quantum', k: {depth}}}) \
                     YIELD node, score RETURN node, score"
                ),
                vec![],
            )
            .await,
        );
        assert!(!dense.is_empty() && !sparse.is_empty());
        let mut expected = namidb_query::exec::fusion::rrf(
            &[&dense, &sparse],
            namidb_query::exec::fusion::DEFAULT_RRF_K,
        );
        expected.truncate(k);

        let rows = run(
            &writer,
            &format!(
                "CALL search.hybrid({{label: 'Doc', query_text: 'quantum', text_property: 'body', \
                 query_vector: $q, vector_property: 'embedding', k: {k}{option}}}) \
                 YIELD node, score RETURN node, score, node.title AS title"
            ),
            q.clone(),
        )
        .await;
        assert_eq!(ids_scores(&rows), expected, "depth {depth}");
        assert_eq!(titles(&rows).len(), k, "every fused hit is hydrated");
    }
}

/// 3.6 c-v2 (F): the hybrid legs on two threads return exactly the rows of
/// the sequential legs, with and without a filter and for both fusions;
/// `NAMIDB_HYBRID_PARALLEL_LEGS=0` (here the thread switch) keeps them
/// sequential and a one-leg search never takes a second thread.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hybrid_parallel_legs_return_the_sequential_rows() {
    use namidb_query::exec::parallel_legs::{set_mode_for_tests, thread_parallel_runs, LegsMode};
    let w = seed("hybrid-parallel-legs").await;
    let both = [
        "CALL search.hybrid({ label: 'Doc', query_text: 'quantum pasta', \
         text_property: 'body', vector_property: 'embedding', query_vector: $q, k: 3 }) \
         YIELD node, score RETURN node.title AS title, score",
        "CALL search.hybrid({ label: 'Doc', query_text: 'quantum', \
         text_property: 'body', vector_property: 'embedding', query_vector: $q, k: 2, \
         alpha: 0.3 }) YIELD node, score RETURN node.title AS title, score",
        "CALL search.hybrid({ label: 'Doc', query_text: 'pasta', \
         text_property: 'body', vector_property: 'embedding', query_vector: $q, k: 3, \
         filter: { title: 'gamma' } }) YIELD node, score RETURN node.title AS title, score",
    ];
    let rows = |rows: &[namidb_query::Row]| -> Vec<(String, u64)> {
        rows.iter()
            .map(|row| {
                let title = match row.get("title") {
                    Some(RuntimeValue::String(title)) => title.clone(),
                    other => panic!("title: {other:?}"),
                };
                let score = match row.get("score") {
                    Some(RuntimeValue::Float(score)) => score.to_bits(),
                    other => panic!("score: {other:?}"),
                };
                (title, score)
            })
            .collect()
    };
    for cypher in both {
        for q in [vec![1.0, 0.0, 0.0], vec![0.2, 0.9, 0.1]] {
            set_mode_for_tests(Some(LegsMode::Off));
            let before = thread_parallel_runs();
            let sequential = run(&w, cypher, q.clone()).await;
            assert_eq!(thread_parallel_runs(), before, "{cypher}");
            set_mode_for_tests(Some(LegsMode::On));
            let parallel = run(&w, cypher, q.clone()).await;
            assert_eq!(thread_parallel_runs(), before + 1, "{cypher}");
            set_mode_for_tests(None);
            assert!(!sequential.is_empty(), "{cypher}");
            assert_eq!(rows(&parallel), rows(&sequential), "{cypher}");
        }
    }
    // One leg: nothing to overlap.
    set_mode_for_tests(Some(LegsMode::On));
    let before = thread_parallel_runs();
    let dense_only = run(
        &w,
        "CALL search.hybrid({ label: 'Doc', vector_property: 'embedding', query_vector: $q, \
         k: 2 }) YIELD node, score RETURN node.title AS title, score",
        vec![1.0, 0.0, 0.0],
    )
    .await;
    set_mode_for_tests(None);
    assert_eq!(thread_parallel_runs(), before);
    assert_eq!(titles(&dense_only), ["alpha", "gamma"]);
}

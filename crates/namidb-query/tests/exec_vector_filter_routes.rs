//! Filtered vector and hybrid executor routes (3.6).
//!
//! Every route a filtered vector search can take (native groups, the member
//! probe, the exact member set, the empty proof, the blind-sized widening)
//! must answer like the exact scan of the filter's members, flushed and with
//! unflushed writes moving nodes into and out of the filter, deletes and
//! re-embeddings. The hydration pipeline and the skipped int8 re-score must
//! return the same rows in the same order as the 3.5.5 paths while making
//! fewer node lookups. Each statement runs on a current-thread runtime, so
//! the per-thread switches and route counts belong to it alone.

#![cfg(feature = "vector-index")]

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::vector_routes::{self as routes, Route, Switch, TextFallback};
use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
use namidb_storage::{NamespacePaths, NodeWriteRecord, Snapshot, WriterSession};
use object_store::memory::InMemory;

const LABEL: &str = "Doc";
const DIM: usize = 16;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![
                PropertyDef::new("embedding", DataType::FloatVector { dim: DIM as u32 }, true)
                    .unwrap(),
                PropertyDef::new("level", DataType::Int64, true).unwrap(),
                PropertyDef::new("parentId", DataType::Utf8, true)
                    .unwrap()
                    .with_indexed(true),
                PropertyDef::new("flag", DataType::Bool, true)
                    .unwrap()
                    .with_indexed(true),
                PropertyDef::new("tag", DataType::Utf8, true).unwrap(),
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

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn unit(&mut self) -> f32 {
        (self.next() % 10_000) as f32 / 10_000.0 - 0.5
    }

    /// Around one of eight cluster centres.
    fn embedding(&mut self) -> Vec<f32> {
        let centre = self.below(8);
        (0..DIM)
            .map(|axis| {
                let base = if axis == centre { 2.0 } else { 0.0 };
                base + self.unit()
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
struct Doc {
    level: i64,
    parent: usize,
    flag: bool,
    tag: usize,
    body: String,
    embedding: Vec<f32>,
}

const WORDS: [&str; 8] = [
    "alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "theta",
];

impl Doc {
    fn random(rng: &mut Rng) -> Doc {
        let words = 2 + rng.below(4);
        let body = (0..words)
            .map(|_| WORDS[rng.below(WORDS.len())])
            .collect::<Vec<_>>()
            .join(" ");
        Doc {
            level: rng.below(12) as i64,
            parent: rng.below(40),
            flag: rng.below(3) != 0,
            tag: rng.below(12),
            body,
            embedding: rng.embedding(),
        }
    }

    fn record(&self) -> NodeWriteRecord {
        let mut properties = BTreeMap::new();
        properties.insert("level".into(), CoreValue::I64(self.level));
        properties.insert(
            "parentId".into(),
            CoreValue::Str(format!("p{}", self.parent)),
        );
        properties.insert("flag".into(), CoreValue::Bool(self.flag));
        properties.insert("tag".into(), CoreValue::Str(format!("t{}", self.tag)));
        properties.insert("body".into(), CoreValue::Str(self.body.clone()));
        properties.insert("embedding".into(), CoreValue::Vec(self.embedding.clone()));
        NodeWriteRecord {
            properties,
            schema_version: 1,
            ..Default::default()
        }
    }
}

type Predicate = fn(&Doc) -> bool;

/// `(procedure filter, the same filter on the model, the route a flushed
/// corpus takes with every 3.6 switch on)`.
const FILTERS: [(&str, Predicate, Route); 7] = [
    // An unindexed integer range admitting ~1/12: more members than the
    // exact set takes.
    ("{level: {lte: 0}}", |d| d.level <= 0, Route::MemberProbe),
    // A broad range (~1/2): the diluted x8 round fills `k`, so the member
    // probe (and its id reads) is not taken.
    ("{level: {lte: 5}}", |d| d.level <= 5, Route::Diluted),
    // A range and an indexed equality: ~1/480, scored exactly.
    (
        "{level: {lte: 0}, parentId: 'p3'}",
        |d| d.level <= 0 && d.parent == 3,
        Route::MembershipFlat,
    ),
    // Admits nothing: proven empty before any probe.
    ("{level: {lt: 0}}", |d| d.level < 0, Route::Empty),
    // An indexed bool equality the index applies natively, alone.
    ("{flag: false}", |d| !d.flag, Route::Native),
    // Native group plus a residual range: probed among members.
    (
        "{flag: true, level: {lte: 1}}",
        |d| d.flag && d.level <= 1,
        Route::MemberProbe,
    ),
    // An equality on a property the index does not materialise.
    ("{tag: 't3'}", |d| d.tag == 3, Route::MemberProbe),
];

fn search(filter: &str, k: usize) -> String {
    format!(
        "CALL search.vector({{label: '{LABEL}', property: 'embedding', query: $v, k: {k}, \
         filter: {filter}}}) YIELD node, score RETURN node, score"
    )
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

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na = a.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
    dot / (na * nb)
}

/// Exact top-`k` `(id, score)` of the members of `keep`, best first.
fn exact(
    model: &BTreeMap<NodeId, Doc>,
    keep: Predicate,
    query: &[f32],
    k: usize,
) -> Vec<(NodeId, f64)> {
    let mut scored: Vec<(NodeId, f64)> = model
        .iter()
        .filter(|(_, doc)| keep(doc))
        .map(|(id, doc)| (*id, cosine(&doc.embedding, query)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k);
    scored
}

/// Same length, same scores rank by rank (f32 precision), same ids except
/// between tied scores.
fn assert_same(context: &str, got: &[(NodeId, f64)], want: &[(NodeId, f64)]) {
    assert_eq!(got.len(), want.len(), "{context}: row count");
    for (rank, ((got_id, got_score), (want_id, want_score))) in got.iter().zip(want).enumerate() {
        assert!(
            (got_score - want_score).abs() <= 1e-5 * want_score.abs().max(1.0),
            "{context}: rank {rank}: score {got_score} vs {want_score}"
        );
        if got_id != want_id {
            let tied = want
                .iter()
                .filter(|(_, score)| (score - want_score).abs() <= 1e-5 * want_score.abs().max(1.0))
                .count();
            assert!(tied > 1, "{context}: rank {rank}: ids differ");
        }
    }
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

async fn indexed_writer(name: &str, quantization: VectorQuantization) -> WriterSession {
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths(name))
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
                quantization,
            },
            false,
        )
        .await
        .unwrap();
    writer
}

async fn corpus(
    name: &str,
    docs: usize,
    quantization: VectorQuantization,
    rng: &mut Rng,
) -> (WriterSession, BTreeMap<NodeId, Doc>) {
    let mut writer = indexed_writer(name, quantization).await;
    let mut model = BTreeMap::new();
    for _ in 0..docs {
        let id = NodeId::new();
        let doc = Doc::random(rng);
        writer.upsert_node(LABEL, id, &doc.record()).unwrap();
        model.insert(id, doc);
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    (writer, model)
}

/// Every filter at k = 10 and 40: the 3.6 routes equal the exact answer;
/// on a flushed corpus (`check_routes`) each takes its expected route with
/// the expected number of index probes, and the 3.5.5 paths answer the
/// same rows.
async fn assert_parity(
    snapshot: &Snapshot<'_>,
    model: &BTreeMap<NodeId, Doc>,
    rng: &mut Rng,
    context: &str,
    check_routes: bool,
) {
    for (filter, keep, route) in FILTERS {
        for k in [10, 40] {
            let query = rng.embedding();
            let mut params = Params::new();
            params.insert("v".into(), RuntimeValue::Vector(query.clone()));
            let cypher = search(filter, k);
            let want = exact(model, keep, &query, k);

            // 3.6 r3 default: the 3.5.5 route (first round, then the member
            // scan); the member probe never runs.
            routes::set_switches_for_tests(Some(routes::ALL_ON));
            let before = routes::thread_counts();
            let deferred_before = routes::thread_member_probes_deferred();
            let got = run(snapshot, &cypher, &params).await;
            let took = routes::thread_counts().since(&before);
            let deferred = routes::thread_member_probes_deferred() - deferred_before;
            assert_same(&format!("{context}: {filter} k={k} (3.6)"), &got, &want);
            if check_routes && route == Route::MemberProbe {
                assert_eq!(
                    took.route(Route::MemberProbe),
                    0,
                    "{context}: {filter} k={k}: {took:?}"
                );
                assert_eq!(deferred, 0, "{context}: {filter} k={k}: {took:?}");
            } else if check_routes {
                assert_eq!(
                    took.route(route),
                    1,
                    "{context}: {filter} k={k}: expected route {route:?}, got {took:?}"
                );
                assert_eq!(deferred, 0, "{context}: {filter} k={k}: {took:?}");
            }

            // `NAMIDB_VECTOR_MEMBER_PROBE_DEFERRED=1`: the member probe only
            // after an under-filled first round, in the member scan's place.
            routes::set_switches_for_tests(Some(routes::ALL_ON));
            routes::set_member_probe_deferred_for_tests(Some(true));
            let before = routes::thread_counts();
            let deferred_before = routes::thread_member_probes_deferred();
            let got = run(snapshot, &cypher, &params).await;
            let took = routes::thread_counts().since(&before);
            let deferred = routes::thread_member_probes_deferred() - deferred_before;
            routes::set_member_probe_deferred_for_tests(None);
            assert_same(
                &format!("{context}: {filter} k={k} (deferred probe)"),
                &got,
                &want,
            );
            if check_routes && took.route(Route::MemberProbe) == 1 {
                assert_eq!(deferred, 1, "{context}: {filter} k={k}: {took:?}");
                assert_eq!(took.rounds, 2, "{context}: {filter} k={k}: {took:?}");
            } else if check_routes {
                assert_eq!(deferred, 0, "{context}: {filter} k={k}: {took:?}");
            }

            // 3.6.0-rc3: the member probe as the first round.
            routes::set_switches_for_tests(Some(routes::ALL_ON));
            routes::set_member_probe_first_for_tests(Some(true));
            let before = routes::thread_counts();
            let got = run(snapshot, &cypher, &params).await;
            let took = routes::thread_counts().since(&before);
            routes::set_member_probe_first_for_tests(None);
            assert_same(
                &format!("{context}: {filter} k={k} (probe first)"),
                &got,
                &want,
            );
            if check_routes {
                assert_eq!(
                    took.route(route),
                    1,
                    "{context}: {filter} k={k}: expected route {route:?}, got {took:?}"
                );
                let rounds = match route {
                    Route::MembershipFlat | Route::Empty => 0,
                    _ => 1,
                };
                assert_eq!(
                    took.rounds, rounds,
                    "{context}: {filter} k={k}: index probes"
                );
            }

            routes::set_switches_for_tests(Some(routes::ALL_OFF));
            let legacy = run(snapshot, &cypher, &params).await;
            routes::set_switches_for_tests(None);
            assert_same(
                &format!("{context}: {filter} k={k} (3.5.5 paths)"),
                &legacy,
                &want,
            );
        }
    }
}

#[tokio::test]
async fn every_filtered_route_answers_like_the_exact_member_scan() {
    let mut rng = Rng(36_002);
    let (mut writer, mut model) =
        corpus("v2-routes", 24_000, VectorQuantization::None, &mut rng).await;
    assert_parity(&writer.snapshot(), &model, &mut rng, "flushed", true).await;

    // Unflushed: nodes moved into and out of the range filter (with new
    // embeddings), flags flipped, tags changed, members deleted and
    // re-embedded.
    let ids: Vec<NodeId> = model.keys().copied().collect();
    for (position, id) in ids.iter().enumerate().take(3_000) {
        let mut doc = model[id].clone();
        match position % 6 {
            0 => {
                doc.level = 0;
                doc.embedding = rng.embedding();
            }
            1 if doc.level <= 0 => doc.level = 7,
            2 => doc.flag = !doc.flag,
            3 => doc.tag = (doc.tag + 3) % 12,
            4 if doc.level <= 1 => {
                writer.tombstone_node(LABEL, *id).unwrap();
                model.remove(id);
                continue;
            }
            5 => doc.embedding = rng.embedding(),
            _ => continue,
        }
        writer.upsert_node(LABEL, *id, &doc.record()).unwrap();
        model.insert(*id, doc);
    }
    writer.commit_batch().await.unwrap();
    assert_parity(&writer.snapshot(), &model, &mut rng, "unflushed", false).await;

    writer.flush(schema()).await.unwrap();
    assert_parity(&writer.snapshot(), &model, &mut rng, "flushed again", false).await;
    writer.compact_l0(&schema()).await.unwrap();
    assert_parity(&writer.snapshot(), &model, &mut rng, "merged", true).await;
}

#[tokio::test]
async fn unsupported_groups_skip_the_doomed_probe_and_size_past_x8() {
    // Without the member probe, a 1-in-12 equality the index cannot apply
    // fills in one blind-sized round (x32), where 3.5.5 asks the index for
    // the groups first and then dilutes an x8 round. Since 3.6 r3 the sizing
    // applies only where no member route stands behind the first round:
    // with the member scan behind it (the default) the first round is
    // 3.5.5's x8; `NAMIDB_VECTOR_MEMBER_PROBE_FIRST=1` keeps 3.6.0-rc3's
    // sizing, which this test pins.
    let mut rng = Rng(36_003);
    let (writer, model) = corpus("v2-sizing", 24_000, VectorQuantization::None, &mut rng).await;
    let snapshot = writer.snapshot();
    let (filter, keep, _) = FILTERS[6];
    for k in [10, 40] {
        let query = rng.embedding();
        let mut params = Params::new();
        params.insert("v".into(), RuntimeValue::Vector(query.clone()));
        let cypher = search(filter, k);
        let want = exact(&model, keep, &query, k);

        // 3.6 r3 default: x8 first round (the member scan behind it).
        routes::set_switches_for_tests(Some(routes::ALL_ON));
        let before = routes::thread_counts();
        let got = run(&snapshot, &cypher, &params).await;
        let took = routes::thread_counts().since(&before);
        assert_same(&format!("{filter} k={k} default"), &got, &want);
        assert_eq!(took.route(Route::MemberProbe), 0, "{took:?}");
        assert!(
            took.index_fetch <= (k * 8) as u64,
            "the first round stays at x8: {took:?}"
        );

        routes::set_switches_for_tests(Some(routes::all_but(&[Switch::MemberProbe])));
        routes::set_member_probe_first_for_tests(Some(true));
        let before = routes::thread_counts();
        let got = run(&snapshot, &cypher, &params).await;
        let took = routes::thread_counts().since(&before);
        routes::set_member_probe_first_for_tests(None);
        assert_same(&format!("{filter} k={k} sized"), &got, &want);
        assert_eq!(took.route(Route::Diluted), 1, "{took:?}");
        assert_eq!(took.rounds, 1, "one sized round, no doomed native probe");

        routes::set_switches_for_tests(Some(routes::ALL_OFF));
        let before = routes::thread_counts();
        let legacy = run(&snapshot, &cypher, &params).await;
        let legacy_took = routes::thread_counts().since(&before);
        routes::set_switches_for_tests(None);
        assert_same(&format!("{filter} k={k} 3.5.5"), &legacy, &want);
        assert!(
            legacy_took.rounds > took.rounds,
            "3.5.5 probes more: {legacy_took:?} vs {took:?}"
        );
    }
}

#[tokio::test]
async fn pipelined_hydration_returns_identical_rows_with_fewer_calls() {
    let mut rng = Rng(36_004);
    const LIVE: usize = 6_000;
    let (writer, _model) = corpus("v2-hydrate", LIVE, VectorQuantization::None, &mut rng).await;
    let snapshot = writer.snapshot();
    let query = rng.embedding();
    let mut params = Params::new();
    params.insert("v".into(), RuntimeValue::Vector(query));
    for k in [1usize, 63, 64, 65, 1000, LIVE + 1000] {
        let cypher = format!(
            "MATCH (d:{LABEL}) RETURN d AS node, cosine_similarity(d.embedding, $v) AS score \
             ORDER BY score DESC LIMIT {k}"
        );
        routes::set_switches_for_tests(Some(routes::ALL_ON));
        let before = routes::thread_counts();
        let pipelined = run(&snapshot, &cypher, &params).await;
        let on = routes::thread_counts().since(&before);
        routes::set_switches_for_tests(Some(routes::all_but(&[Switch::HydratePipeline])));
        let before = routes::thread_counts();
        let serial = run(&snapshot, &cypher, &params).await;
        let off = routes::thread_counts().since(&before);
        routes::set_switches_for_tests(None);
        assert_eq!(pipelined, serial, "k={k}: rows and order");
        let rows = k.min(LIVE);
        assert_eq!(pipelined.len(), rows, "k={k}");
        assert_eq!(
            on.hydrate_calls as usize,
            rows.div_ceil(1024),
            "k={k}: {on:?}"
        );
        assert_eq!(
            off.hydrate_calls as usize,
            rows.div_ceil(64),
            "k={k}: {off:?}"
        );
    }

    // A filter that has to read the node (no member set): the windows grow
    // instead of staying at 64, with the same rows.
    for k in [10usize, 300] {
        let cypher = format!(
            "MATCH (d:{LABEL}) WHERE abs(d.level - 3) <= 0 \
             RETURN d AS node, cosine_similarity(d.embedding, $v) AS score \
             ORDER BY score DESC LIMIT {k}"
        );
        routes::set_switches_for_tests(Some(routes::ALL_ON));
        let pipelined = run(&snapshot, &cypher, &params).await;
        routes::set_switches_for_tests(Some(routes::all_but(&[Switch::HydratePipeline])));
        let serial = run(&snapshot, &cypher, &params).await;
        routes::set_switches_for_tests(None);
        assert_eq!(pipelined, serial, "residual k={k}: rows and order");
    }
}

#[tokio::test]
async fn an_int8_descriptor_on_an_exact_base_is_not_rescored() {
    let mut rng = Rng(36_005);
    let (writer, _model) = corpus("v2-int8", 3_000, VectorQuantization::Int8, &mut rng).await;
    let snapshot = writer.snapshot();
    for _ in 0..4 {
        let mut params = Params::new();
        params.insert("v".into(), RuntimeValue::Vector(rng.embedding()));
        let cypher = format!(
            "CALL search.vector({{label: '{LABEL}', property: 'embedding', query: $v, k: 10}}) \
             YIELD node, score RETURN node, score"
        );
        routes::set_switches_for_tests(Some(routes::ALL_ON));
        let skipped_before = routes::counters().rescore_skipped;
        let before = routes::thread_counts();
        let exact_scores = run(&snapshot, &cypher, &params).await;
        let on = routes::thread_counts().since(&before);
        assert!(routes::counters().rescore_skipped > skipped_before);
        routes::set_switches_for_tests(Some(routes::all_but(&[Switch::SkipExactRescore])));
        let before = routes::thread_counts();
        let rescored = run(&snapshot, &cypher, &params).await;
        let off = routes::thread_counts().since(&before);
        routes::set_switches_for_tests(None);
        assert_same("int8 descriptor", &exact_scores, &rescored);
        // Only the 10 winners are read (3.5.5 re-scores a pool of 40 first).
        assert_eq!(on.hydrate_ids, 10, "{on:?}");
        assert_eq!(off.hydrate_ids, 40, "{off:?}");
    }
}

/// Skipping the int8 re-score saves only the hydration: the index is still
/// asked for the 3.5.5 pool of `4k` hits at every `k` (a `k > 16` asked for
/// `k` probed a quarter of the rows 3.5.5 probed), unfiltered and filtered.
#[tokio::test]
async fn a_skipped_int8_rescore_keeps_the_probe_width() {
    let mut rng = Rng(36_015);
    let (writer, _model) = corpus("v2-int8-width", 3_000, VectorQuantization::Int8, &mut rng).await;
    let snapshot = writer.snapshot();
    for k in [10usize, 100, 400] {
        let mut params = Params::new();
        params.insert("v".into(), RuntimeValue::Vector(rng.embedding()));
        let cypher = format!(
            "CALL search.vector({{label: '{LABEL}', property: 'embedding', query: $v, k: {k}}}) \
             YIELD node, score RETURN node, score"
        );
        routes::set_switches_for_tests(Some(routes::ALL_ON));
        let before = routes::thread_counts();
        let skipped = run(&snapshot, &cypher, &params).await;
        let on = routes::thread_counts().since(&before);
        routes::set_switches_for_tests(Some(routes::all_but(&[Switch::SkipExactRescore])));
        let before = routes::thread_counts();
        let rescored = run(&snapshot, &cypher, &params).await;
        let off = routes::thread_counts().since(&before);
        routes::set_switches_for_tests(None);
        assert_same(&format!("k={k}"), &skipped, &rescored);
        assert_eq!(off.index_fetch, 4 * k as u64, "k={k}: {off:?}");
        assert_eq!(on.index_fetch, off.index_fetch, "k={k}: {on:?}");
        assert_eq!(on.hydrate_ids, k as u64, "k={k}: {on:?}");
    }
}

#[tokio::test]
async fn filtered_hybrid_fuses_the_same_legs_on_every_route() {
    let mut rng = Rng(36_006);
    let (writer, _model) = corpus("v2-hybrid", 12_000, VectorQuantization::None, &mut rng).await;
    let snapshot = writer.snapshot();
    for (filter, _, _) in FILTERS {
        let mut params = Params::new();
        params.insert("v".into(), RuntimeValue::Vector(rng.embedding()));
        let cypher = format!(
            "CALL search.hybrid({{label: '{LABEL}', query_text: 'alpha omega', \
             text_property: 'body', query_vector: $v, vector_property: 'embedding', k: 10, \
             filter: {filter}}}) YIELD node, score RETURN node, score"
        );
        routes::set_switches_for_tests(Some(routes::ALL_ON));
        let before = routes::thread_counts();
        let fused = run(&snapshot, &cypher, &params).await;
        let took = routes::thread_counts().since(&before);
        routes::set_switches_for_tests(Some(routes::ALL_OFF));
        let legacy = run(&snapshot, &cypher, &params).await;
        routes::set_switches_for_tests(None);
        assert_eq!(fused, legacy, "{filter}: fused rows and scores");
        // No full-text index: the filtered sparse leg is the exact scan.
        assert_eq!(took.text_fallback(TextFallback::NoIndex), 1, "{took:?}");
    }
}

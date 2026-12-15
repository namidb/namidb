//! 3.6 r3 (ab2-03): a filter with a known member set takes the 3.5.5 route
//! by default (the x8 first round, then the member scan after an
//! under-filled one); the member probe runs only behind its knobs.
//!
//! A dense member probe sees as many members as an unfiltered probe sees
//! rows, so for a filter admitting a few percent of the label it reads every
//! row, while the 3.5.5 first round reads about the unfiltered width and
//! fills `k` whenever the members sit near the query. These tests count the
//! rows the vector index scores (`vector_telemetry::counters().probed_rows`)
//! and the routes, and check that:
//!
//! - when the members cluster near the query, the default scores far fewer
//!   rows than the member probe as the first round (3.6.0-rc3) and no more
//!   than the 3.5.5 paths, in one round;
//! - when they do not, the default answers with the 3.5.5 member scan, no
//!   member probe, and no more rows than the 3.5.5 paths;
//! - with `NAMIDB_VECTOR_MEMBER_PROBE_DEFERRED=1` the member probe takes
//!   the member scan's place;
//! - every mode returns `k` members, each with its exact score, best first;
//! - the member scan returns the exact top-`k` of the members, and the
//!   3.5.5 first round returns the `k` best members of its unfiltered
//!   over-fetch (an approximate probe like any unfiltered search, so not
//!   always the exact top-`k`: see the correlated case).
//!
//! This file holds one test so the process-wide counters are its own.

#![cfg(feature = "vector-index")]

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::vector_routes::{self as routes, Route};
use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
use namidb_storage::{NamespacePaths, NodeWriteRecord, Snapshot, WriterSession};
use object_store::memory::InMemory;

const LABEL: &str = "Doc";
const DIM: usize = 16;
/// A 1-in-12 filter admits ~5,000 nodes, above the 4,096-node cap under
/// which an under-filled round scores the members flat (the same in 3.5.5),
/// so the member routes are what answers it.
const DOCS: usize = 60_000;
/// Leaves of 80 rows: the 128-leaf floor of a probe is ~10k rows of the 60k
/// (the 3.5.5 first round finds the exact top `k` of clustered members),
/// and a dense member probe of a 1-in-12 filter reads them all.
const PAGE_ROWS: &str = "80";

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![
                PropertyDef::new("embedding", DataType::FloatVector { dim: DIM as u32 }, true)
                    .unwrap(),
                PropertyDef::new("level", DataType::Int64, true).unwrap(),
                PropertyDef::new("near", DataType::Int64, true).unwrap(),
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

    fn around(&mut self, centre: usize) -> Vec<f32> {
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
    /// Uncorrelated with the embedding: `level <= 0` admits ~1/12.
    level: i64,
    /// Correlated: `near <= 0` admits ~1/12, every one of them around
    /// centre 3.
    near: i64,
    embedding: Vec<f32>,
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na = a.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn exact(
    model: &BTreeMap<NodeId, Doc>,
    keep: fn(&Doc) -> bool,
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

/// The contract of every filtered route: `k` rows (the filter admits more
/// than `k`), distinct, all members, each with its exact score, best first.
fn assert_members(
    context: &str,
    got: &[(NodeId, f64)],
    model: &BTreeMap<NodeId, Doc>,
    keep: fn(&Doc) -> bool,
    query: &[f32],
    k: usize,
) {
    assert_eq!(got.len(), k, "{context}: row count");
    let distinct: std::collections::BTreeSet<NodeId> = got.iter().map(|(id, _)| *id).collect();
    assert_eq!(distinct.len(), k, "{context}: duplicate rows");
    for (rank, (id, score)) in got.iter().enumerate() {
        let doc = model
            .get(id)
            .unwrap_or_else(|| panic!("{context}: rank {rank}: unknown node"));
        assert!(keep(doc), "{context}: rank {rank}: not a member");
        let exact = cosine(&doc.embedding, query);
        assert!(
            (exact - score).abs() <= 1e-5 * exact.abs().max(1.0),
            "{context}: rank {rank}: score {score}, exact {exact}"
        );
    }
    assert!(
        got.windows(2).all(|pair| pair[0].1 >= pair[1].1),
        "{context}: not best first"
    );
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// 3.6 r3 default.
    Default,
    /// 3.6.0-rc3: `NAMIDB_VECTOR_MEMBER_PROBE_FIRST=1`.
    ProbeFirst,
    /// `NAMIDB_VECTOR_MEMBER_PROBE_DEFERRED=1`: the member probe in the
    /// member scan's place.
    Deferred,
    /// Every 3.6 switch off: the 3.5.5 paths.
    Legacy,
}

/// `(rows, route counts, answer)` of one statement in `mode`, checked
/// against `want` when given.
async fn measured(
    snapshot: &Snapshot<'_>,
    cypher: &str,
    params: &Params,
    want: Option<&[(NodeId, f64)]>,
    mode: Mode,
    context: &str,
) -> (u64, routes::ThreadRouteCounts, Vec<(NodeId, f64)>) {
    routes::set_switches_for_tests(Some(if mode == Mode::Legacy {
        routes::ALL_OFF
    } else {
        routes::ALL_ON
    }));
    routes::set_member_probe_first_for_tests(Some(mode == Mode::ProbeFirst));
    routes::set_member_probe_deferred_for_tests(Some(mode == Mode::Deferred));
    let rows_before = namidb_storage::vector_telemetry::counters().probed_rows;
    let before = routes::thread_counts();
    let got = run(snapshot, cypher, params).await;
    let took = routes::thread_counts().since(&before);
    let rows = namidb_storage::vector_telemetry::counters().probed_rows - rows_before;
    routes::set_member_probe_first_for_tests(None);
    routes::set_member_probe_deferred_for_tests(None);
    routes::set_switches_for_tests(None);
    if let Some(want) = want {
        assert_same(&format!("{context} ({mode:?})"), &got, want);
    }
    (rows, took, got)
}

#[tokio::test(flavor = "current_thread")]
async fn filtered_search_takes_the_3_5_5_member_route_by_default() {
    // Read by every index build of this process (this binary's only test).
    std::env::set_var("NAMIDB_VECTOR_PAGE_ROWS", PAGE_ROWS);
    let mut rng = Rng(36_303);
    let paths = NamespacePaths::new("tenants", NamespaceId::new("r3-probe-order").unwrap());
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
        let near = rng.below(12) as i64;
        let centre = if near == 0 { 3 } else { rng.below(8) };
        let doc = Doc {
            level: rng.below(12) as i64,
            near,
            embedding: rng.around(centre),
        };
        let mut properties = BTreeMap::new();
        properties.insert("level".into(), CoreValue::I64(doc.level));
        properties.insert("near".into(), CoreValue::I64(doc.near));
        properties.insert("embedding".into(), CoreValue::Vec(doc.embedding.clone()));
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
        model.insert(id, doc);
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    let snapshot = writer.snapshot();

    let search = |filter: &str, k: usize| {
        format!(
            "CALL search.vector({{label: '{LABEL}', property: 'embedding', query: $v, k: {k}, \
             filter: {filter}}}) YIELD node, score RETURN node, score"
        )
    };

    // Members around the query: the first round fills `k`.
    //
    // That round (3.5.5's, the default) asks the index for an unfiltered
    // over-fetch of `8k` candidates and keeps the `k` best members. Like
    // any unfiltered search it probes the leaves nearest the query, not all
    // of them: this index has no RaBitQ codes, so `ef = 8k` probes
    // `max(ef / 4, 64)` = 64-80 of the 750 leaves (5-6.4k rows), and about
    // 12k rows lie around centre 3. A true top-`k` member in a leaf the
    // probe did not reach is not returned, as an unfiltered search misses
    // it too: k = 40 missed one member in 1 of 30 index builds on 3.8 and
    // in 3 of 30 on 3.7.0 (the same route), and never with every leaf
    // probed (`NAMIDB_VECTOR_MIN_NPROBE=100000`, 30 builds each). So the
    // round is checked against what it promises: the `k` best members of
    // the same unfiltered over-fetch, each with its exact score.
    let mut correlated = (0u64, 0u64, 0u64);
    for k in [10, 40] {
        let query = rng.around(3);
        let mut params = Params::new();
        params.insert("v".into(), RuntimeValue::Vector(query.clone()));
        let cypher = search("{near: {lte: 0}}", k);
        let keep: fn(&Doc) -> bool = |doc| doc.near <= 0;
        let context = format!("correlated k={k}");
        let overfetch = 8 * k;
        let unfiltered = format!(
            "CALL search.vector({{label: '{LABEL}', property: 'embedding', query: $v, \
             k: {overfetch}, ef: {overfetch}}}) YIELD node, score RETURN node, score"
        );
        let first_round: Vec<(NodeId, f64)> = run(&snapshot, &unfiltered, &params)
            .await
            .into_iter()
            .filter(|(id, _)| keep(&model[id]))
            .take(k)
            .collect();
        assert_members(
            &format!("{context} (unfiltered over-fetch)"),
            &first_round,
            &model,
            keep,
            &query,
            k,
        );
        let (default_rows, took, got) = measured(
            &snapshot,
            &cypher,
            &params,
            Some(&first_round),
            Mode::Default,
            &context,
        )
        .await;
        assert_members(
            &format!("{context} (Default)"),
            &got,
            &model,
            keep,
            &query,
            k,
        );
        assert_eq!(took.route(Route::MemberProbe), 0, "{context}: {took:?}");
        assert_eq!(took.rounds, 1, "{context}: {took:?}");
        // The opt-in member probe reads every member's row, so it returns
        // the exact top-`k` of the members (60/60 index builds on 3.8 and
        // on 3.7.0 at k = 10 and 40).
        let members_top = exact(&model, keep, &query, k);
        let (first_rows, took, got) = measured(
            &snapshot,
            &cypher,
            &params,
            Some(&members_top),
            Mode::ProbeFirst,
            &context,
        )
        .await;
        assert_members(
            &format!("{context} (ProbeFirst)"),
            &got,
            &model,
            keep,
            &query,
            k,
        );
        assert_eq!(took.route(Route::MemberProbe), 1, "{context}: {took:?}");
        let (legacy_rows, _, got) = measured(
            &snapshot,
            &cypher,
            &params,
            Some(&first_round),
            Mode::Legacy,
            &context,
        )
        .await;
        assert_members(
            &format!("{context} (Legacy)"),
            &got,
            &model,
            keep,
            &query,
            k,
        );
        correlated.0 += default_rows;
        correlated.1 += first_rows;
        correlated.2 += legacy_rows;
    }
    let (default_rows, first_rows, legacy_rows) = correlated;
    assert!(
        default_rows * 3 <= first_rows,
        "a first round that fills `k` must not pay the member probe: \
         default {default_rows} rows, probe first {first_rows}"
    );
    assert!(
        default_rows <= legacy_rows,
        "never more rows than 3.5.5: default {default_rows}, 3.5.5 {legacy_rows}"
    );

    // Members spread over the corpus: the first round under-fills and the
    // 3.5.5 member scan answers (the member probe only behind its knob).
    let mut spread = (0u64, 0u64, 0u64);
    // k / 12 members among an x8 round's hits: under-filled at these k.
    for k in [30, 40] {
        let centre = rng.below(8);
        let query = rng.around(centre);
        let mut params = Params::new();
        params.insert("v".into(), RuntimeValue::Vector(query.clone()));
        let cypher = search("{level: {lte: 0}}", k);
        let want = exact(&model, |doc| doc.level <= 0, &query, k);
        let context = format!("spread k={k}");
        let deferred_before = routes::thread_member_probes_deferred();
        let (default_rows, took, _) = measured(
            &snapshot,
            &cypher,
            &params,
            Some(&want),
            Mode::Default,
            &context,
        )
        .await;
        assert_eq!(took.route(Route::MemberProbe), 0, "{context}: {took:?}");
        assert_eq!(took.route(Route::MemberScan), 1, "{context}: {took:?}");
        assert_eq!(
            routes::thread_member_probes_deferred(),
            deferred_before,
            "{context}: the default never defers to the member probe"
        );
        let (legacy_rows, took_legacy, _) = measured(
            &snapshot,
            &cypher,
            &params,
            Some(&want),
            Mode::Legacy,
            &context,
        )
        .await;
        assert_eq!(
            took_legacy.route(Route::MemberScan),
            1,
            "{context}: {took_legacy:?}"
        );
        let deferred_before = routes::thread_member_probes_deferred();
        let (deferred_rows, took, _) = measured(
            &snapshot,
            &cypher,
            &params,
            Some(&want),
            Mode::Deferred,
            &context,
        )
        .await;
        assert_eq!(
            routes::thread_member_probes_deferred() - deferred_before,
            1,
            "{context}: an under-filled first round hands over to the member probe: {took:?}"
        );
        assert_eq!(took.route(Route::MemberScan), 0, "{context}: {took:?}");
        spread.0 += default_rows;
        spread.1 += legacy_rows;
        spread.2 += deferred_rows;
    }
    let (default_rows, legacy_rows, deferred_rows) = spread;
    assert!(
        default_rows <= legacy_rows,
        "never more rows than 3.5.5 (first round + member scan): \
         default {default_rows}, 3.5.5 {legacy_rows}"
    );
    eprintln!(
        "spread: default {default_rows} rows, 3.5.5 {legacy_rows}, deferred probe {deferred_rows}"
    );
}

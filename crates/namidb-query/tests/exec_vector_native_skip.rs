//! 3.8 (S8): a filtered vector search whose filter the index decides
//! natively (every conjunct a String/Bool equality on a property the index
//! keeps postings for) answers without building the filter's exact member
//! set: that set only re-checked native hits, and building it read the
//! filter's column over the whole label the first time a value was seen,
//! which after a restart outlasted the statement timeout. Rows and scores
//! stay those of the exact member scan, flushed and with unflushed writes,
//! for search.vector and the hybrid dense leg, with the switch on or off.

#![cfg(feature = "vector-index")]

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::vector_routes::{self as routes, Route, Switch};
use namidb_query::{
    execute, filter_membership_ids_for_tests, filter_membership_paths, filter_membership_seeks,
    lower, optimize, parse, warm_filter_partitions, Params, RuntimeValue, StatsCatalog,
};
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

/// `(procedure filter, the same filter on the model, whether the index
/// decides it natively)`.
const FILTERS: [(&str, Predicate, bool); 5] = [
    ("{flag: false}", |d| !d.flag, true),
    ("{parentId: 'p3'}", |d| d.parent == 3, true),
    (
        "{parentId: {in: ['p1', 'p7', 'p30']}}",
        |d| [1, 7, 30].contains(&d.parent),
        true,
    ),
    (
        "{flag: true, parentId: 'p5'}",
        |d| d.flag && d.parent == 5,
        true,
    ),
    // A residual range: the set is still built and used.
    (
        "{flag: true, level: {lte: 1}}",
        |d| d.flag && d.level <= 1,
        false,
    ),
];

fn search(filter: &str, k: usize) -> String {
    format!(
        "CALL search.vector({{label: '{LABEL}', property: 'embedding', query: $v, k: {k}, \
         filter: {filter}}}) YIELD node, score RETURN node, score"
    )
}

fn hybrid(filter: &str) -> String {
    format!(
        "CALL search.hybrid({{label: '{LABEL}', query_text: 'alpha omega', \
         text_property: 'body', query_vector: $v, vector_property: 'embedding', k: 10, \
         filter: {filter}}}) YIELD node, score RETURN node, score"
    )
}

/// Every filter: the exact answer with the skip on and off, and with the
/// skip on, a natively decided filter builds no set and reads no column.
async fn assert_skip(
    snapshot: &Snapshot<'_>,
    model: &BTreeMap<NodeId, Doc>,
    rng: &mut Rng,
    context: &str,
    index_serves: bool,
    check_route: bool,
) {
    let skip_off = routes::all_but(&[Switch::NativeSkipMembership]);
    for (filter, keep, native) in FILTERS {
        for k in [10, 40] {
            let query = rng.embedding();
            let mut params = Params::new();
            params.insert("v".into(), RuntimeValue::Vector(query.clone()));
            let cypher = search(filter, k);
            let want = exact(model, keep, &query, k);

            routes::set_switches_for_tests(Some(routes::ALL_ON));
            let skipped_before = routes::membership_skipped_totals();
            let paths_before = filter_membership_paths();
            let seeks_before = filter_membership_seeks();
            let routes_before = routes::thread_counts();
            let got = run(snapshot, &cypher, &params).await;
            let took = routes::thread_counts().since(&routes_before);
            let skipped = routes::membership_skipped_totals();
            assert_same(&format!("{context}: {filter} k={k} (skip)"), &got, &want);
            if native && index_serves {
                assert_eq!(
                    skipped.0 - skipped_before.0,
                    1,
                    "{context}: {filter} k={k}: the set was skipped"
                );
                assert_eq!(
                    filter_membership_paths(),
                    paths_before,
                    "{context}: {filter} k={k}: no set was served or read"
                );
                assert_eq!(
                    filter_membership_seeks(),
                    seeks_before,
                    "{context}: {filter} k={k}: no index seek"
                );
                if check_route {
                    assert_eq!(
                        took.route(Route::Native),
                        1,
                        "{context}: {filter}: {took:?}"
                    );
                }
            } else if !native {
                assert_eq!(
                    skipped.0, skipped_before.0,
                    "{context}: {filter}: not native"
                );
            }

            routes::set_switches_for_tests(Some(skip_off));
            let skipped_before = routes::membership_skipped_totals();
            let legacy = run(snapshot, &cypher, &params).await;
            assert_eq!(
                routes::membership_skipped_totals().0,
                skipped_before.0,
                "{context}: {filter}: switch off"
            );
            assert_same(&format!("{context}: {filter} k={k} (set)"), &legacy, &want);
            routes::set_switches_for_tests(None);
        }
        // The hybrid dense leg (identity-only materialization) fuses the
        // same rows either way.
        let mut params = Params::new();
        params.insert("v".into(), RuntimeValue::Vector(rng.embedding()));
        routes::set_switches_for_tests(Some(routes::ALL_ON));
        let fused = run(snapshot, &hybrid(filter), &params).await;
        routes::set_switches_for_tests(Some(skip_off));
        let with_set = run(snapshot, &hybrid(filter), &params).await;
        routes::set_switches_for_tests(None);
        assert_eq!(
            fused, with_set,
            "{context}: {filter}: hybrid rows and scores"
        );
    }
}

#[tokio::test]
async fn a_natively_decided_filter_skips_its_member_set_and_answers_exactly() {
    let mut rng = Rng(38_008);
    let (mut writer, mut model) =
        corpus("s8-skip", 12_000, VectorQuantization::None, &mut rng).await;
    assert_skip(&writer.snapshot(), &model, &mut rng, "flushed", true, true).await;

    // Unflushed writes the index has not seen: parents and flags changed
    // (nodes moved into and out of the filters), members deleted and
    // re-embedded, new members.
    let ids: Vec<NodeId> = model.keys().copied().collect();
    for (position, id) in ids.iter().enumerate().take(1_500) {
        let mut doc = model[id].clone();
        match position % 5 {
            0 => doc.parent = 3,
            1 => doc.flag = !doc.flag,
            2 => {
                writer.tombstone_node(LABEL, *id).unwrap();
                model.remove(id);
                continue;
            }
            3 => doc.embedding = rng.embedding(),
            _ => doc.parent = (doc.parent + 1) % 40,
        }
        writer.upsert_node(LABEL, *id, &doc.record()).unwrap();
        model.insert(*id, doc);
    }
    for _ in 0..300 {
        let id = NodeId::new();
        let mut doc = Doc::random(&mut rng);
        doc.parent = 7;
        writer.upsert_node(LABEL, id, &doc.record()).unwrap();
        model.insert(id, doc);
    }
    writer.commit_batch().await.unwrap();
    assert_skip(
        &writer.snapshot(),
        &model,
        &mut rng,
        "unflushed",
        true,
        false,
    )
    .await;

    writer.flush(schema()).await.unwrap();
    // A flushed SST the index has not absorbed: the exact scan answers.
    assert_skip(
        &writer.snapshot(),
        &model,
        &mut rng,
        "flushed again",
        false,
        false,
    )
    .await;
    writer.compact_l0(&schema()).await.unwrap();
    assert_skip(&writer.snapshot(), &model, &mut rng, "merged", true, true).await;

    // The open-time warm-up builds (or finds built) the partition of each
    // native filter property, and a filter that needs its set then reads
    // no column.
    namidb_query::set_filter_membership_builds_for_tests(Some(true), None, 0);
    let warmed = warm_filter_partitions(&writer.snapshot()).await;
    assert_eq!((warmed.built, warmed.failed), (2, 0), "{warmed:?}");
    let recomputed = filter_membership_paths().3;
    let snapshot = writer.snapshot();
    let ids = filter_membership_ids_for_tests(
        &snapshot,
        LABEL,
        &RuntimeValue::Map(
            [("parentId".to_string(), RuntimeValue::String("p11".into()))]
                .into_iter()
                .collect(),
        ),
        false,
    )
    .await
    .unwrap()
    .unwrap();
    let want = model
        .iter()
        .filter(|(_, doc)| doc.parent == 11)
        .map(|(id, _)| *id)
        .collect::<Vec<_>>();
    assert_eq!(ids, want, "a warmed partition answers exactly");
    assert_eq!(filter_membership_paths().3, recomputed, "no column read");
}

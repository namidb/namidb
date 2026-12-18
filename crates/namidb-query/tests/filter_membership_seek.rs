//! A search filter whose equality/IN conjunct is served by a property index
//! resolves its membership set through that index instead of reading the
//! filter's columns over the whole label. The two routes must name exactly
//! the same nodes, whatever the order of creates, value moves, relabels,
//! deletes, flushes, merges and restarts, unflushed or flushed, and inside a
//! write transaction that sees its own staged rows. The index route must
//! decline (and the column read answer) for a filter with no indexed
//! equality conjunct and for a value that admits more nodes than its cap.
//! (Its own test binary: the route counters are process-wide.)

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{
    filter_membership_ids_for_tests, filter_membership_seek_budget,
    filter_membership_seek_budget_declines, filter_membership_seek_cache_hits,
    filter_membership_seek_ids_for_tests, filter_membership_seek_speculation,
    filter_membership_seeks, set_filter_membership_seek_cap_for_tests,
    set_filter_membership_seek_population_divisor, with_query_memory, QueryMemoryBudget,
    QueryMemoryPool, RuntimeValue,
};
use namidb_storage::{NamespacePaths, NodeWriteRecord, Snapshot, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const LABEL: &str = "Section";
const OTHER: &str = "Doc";
const PARENTS: usize = 9;

/// The route counters are process-wide: tests that read them run one at a
/// time.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn schema() -> Schema {
    let props = || {
        vec![
            PropertyDef::new("parentId", DataType::Utf8, true)
                .unwrap()
                .with_indexed(true),
            PropertyDef::new("rank", DataType::Int64, true)
                .unwrap()
                .with_indexed(true),
            PropertyDef::new("level", DataType::Int64, true).unwrap(),
            PropertyDef::new("active", DataType::Bool, true).unwrap(),
        ]
    };
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: props(),
        })
        .unwrap()
        .label(LabelDef {
            name: OTHER.into(),
            properties: props(),
        })
        .unwrap()
        .build()
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

#[derive(Clone)]
struct Section {
    label: &'static str,
    parent: usize,
    rank: i64,
    level: i64,
    active: bool,
}

impl Section {
    fn record(&self) -> NodeWriteRecord {
        let mut properties = BTreeMap::new();
        properties.insert("parentId".into(), CoreValue::Str(parent(self.parent)));
        properties.insert("rank".into(), CoreValue::I64(self.rank));
        properties.insert("level".into(), CoreValue::I64(self.level));
        properties.insert("active".into(), CoreValue::Bool(self.active));
        NodeWriteRecord {
            properties,
            schema_version: 1,
            ..Default::default()
        }
    }
}

fn parent(n: usize) -> String {
    format!("p{n}")
}

fn map(entries: &[(&str, RuntimeValue)]) -> RuntimeValue {
    RuntimeValue::Map(
        entries
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone()))
            .collect(),
    )
}

fn string(text: &str) -> RuntimeValue {
    RuntimeValue::String(text.into())
}

/// Whether the index route serves a filter.
#[derive(Clone, Copy, PartialEq)]
enum Route {
    /// Always, outside a write transaction (which keys numbers apart, so
    /// storage declines a numeric probe there).
    Index,
    /// When the property's postings can answer it.
    Either,
    /// Never: no indexed equality conjunct.
    Columns,
}

/// `(filter, how it is served)`.
fn filters() -> Vec<(RuntimeValue, Route)> {
    let lte = |n: i64| map(&[("lte", RuntimeValue::Integer(n))]);
    vec![
        (map(&[("parentId", string("p1"))]), Route::Index),
        (map(&[("parentId", string("p4"))]), Route::Index),
        // A value no node has.
        (map(&[("parentId", string("p-none"))]), Route::Index),
        // IN, a bare list and an explicit `in`.
        (
            map(&[(
                "parentId",
                RuntimeValue::List(vec![string("p2"), string("p3"), string("p-none")]),
            )]),
            Route::Index,
        ),
        (
            map(&[(
                "parentId",
                map(&[("in", RuntimeValue::List(vec![string("p0"), string("p5")]))]),
            )]),
            Route::Index,
        ),
        // A residual conjunct the index cannot decide.
        (
            map(&[
                ("parentId", string("p2")),
                ("active", RuntimeValue::Bool(true)),
            ]),
            Route::Index,
        ),
        (
            map(&[("parentId", string("p6")), ("level", lte(2))]),
            Route::Index,
        ),
        // Two indexed conjuncts.
        (
            map(&[
                ("parentId", string("p3")),
                ("rank", RuntimeValue::Integer(3)),
            ]),
            Route::Index,
        ),
        // Numbers: Cypher `3 = 3.0` holds, and so must the index route.
        (map(&[("rank", RuntimeValue::Integer(3))]), Route::Index),
        (map(&[("rank", RuntimeValue::Float(3.0))]), Route::Index),
        (map(&[("rank", RuntimeValue::Float(3.5))]), Route::Index),
        (
            map(&[(
                "rank",
                RuntimeValue::List(vec![RuntimeValue::Integer(1), RuntimeValue::Float(2.0)]),
            )]),
            Route::Index,
        ),
        // A number never equals the string that spells it.
        (
            map(&[("parentId", RuntimeValue::Integer(1))]),
            Route::Either,
        ),
        // Filters with no indexed equality conjunct: the column read.
        (map(&[("active", RuntimeValue::Bool(true))]), Route::Columns),
        (map(&[("level", lte(4))]), Route::Columns),
        (
            map(&[("parentId", map(&[("ne", string("p1"))]))]),
            Route::Columns,
        ),
    ]
}

/// Ground truth: the filter evaluated on the model.
fn model_ids(docs: &BTreeMap<NodeId, Section>, filter: &RuntimeValue) -> Vec<NodeId> {
    fn matches(doc: &Section, key: &str, condition: &RuntimeValue) -> bool {
        let num = |value: &RuntimeValue| match value {
            RuntimeValue::Integer(n) => Some(*n as f64),
            RuntimeValue::Float(n) => Some(*n),
            _ => None,
        };
        let eq = |value: &RuntimeValue| match (key, value) {
            ("parentId", RuntimeValue::String(text)) => parent(doc.parent) == *text,
            ("parentId", _) => false,
            ("rank", value) => num(value) == Some(doc.rank as f64),
            ("active", RuntimeValue::Bool(flag)) => doc.active == *flag,
            other => unreachable!("{other:?}"),
        };
        match condition {
            RuntimeValue::List(values) => values.iter().any(eq),
            RuntimeValue::Map(ops) => ops.iter().all(|(op, value)| match op.as_str() {
                "in" => match value {
                    RuntimeValue::List(values) => values.iter().any(eq),
                    _ => unreachable!(),
                },
                "ne" => !eq(value),
                "lte" => match key {
                    "level" => num(value).is_some_and(|n| (doc.level as f64) <= n),
                    _ => unreachable!(),
                },
                other => unreachable!("{other}"),
            }),
            scalar => eq(scalar),
        }
    }
    let RuntimeValue::Map(conditions) = filter else {
        unreachable!()
    };
    docs.iter()
        .filter(|(_, doc)| doc.label == LABEL)
        .filter(|(_, doc)| {
            conditions
                .iter()
                .all(|(key, condition)| matches(doc, key, condition))
        })
        .map(|(id, _)| *id)
        .collect()
}

/// Every filter: the index route, when it serves, names exactly the nodes
/// the column read does, the set kept across statements (built either way,
/// then carried or patched over writes, flushes, compactions and reopens)
/// names them too, and all agree with the model.
async fn assert_exact(
    snapshot: &Snapshot<'_>,
    docs: &BTreeMap<NodeId, Section>,
    in_transaction: bool,
    context: &str,
) {
    for (filter, route) in filters() {
        let seek = filter_membership_seek_ids_for_tests(snapshot, LABEL, &filter)
            .await
            .unwrap();
        let exact = filter_membership_ids_for_tests(snapshot, LABEL, &filter, true)
            .await
            .unwrap();
        let model = model_ids(docs, &filter);
        assert_eq!(
            exact.as_deref(),
            Some(model.as_slice()),
            "{context}: column read {filter:?}"
        );
        let kept = filter_membership_ids_for_tests(snapshot, LABEL, &filter, false)
            .await
            .unwrap();
        assert_eq!(
            kept.as_deref(),
            Some(model.as_slice()),
            "{context}: kept set {filter:?}"
        );
        // A write transaction keys numbers apart, so storage declines a
        // numeric probe there; everything else is served.
        let numeric = matches!(&filter, RuntimeValue::Map(m) if m.contains_key("rank"));
        match route {
            Route::Index if !(in_transaction && numeric) => {
                assert_eq!(
                    seek.as_deref(),
                    Some(model.as_slice()),
                    "{context}: index {filter:?}"
                )
            }
            Route::Index | Route::Either => {
                if let Some(seek) = seek {
                    assert_eq!(seek, model, "{context}: index {filter:?}");
                }
            }
            Route::Columns => {
                assert_eq!(seek, None, "{context}: {filter:?} has no indexed equality")
            }
        }
    }
}

async fn randomized(seed: u64) {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let name = format!("membership-seek-{seed}");
    let mut writer = WriterSession::open(store.clone(), paths(&name))
        .await
        .unwrap();
    let mut rng = Rng(seed);
    let mut docs: BTreeMap<NodeId, Section> = BTreeMap::new();
    let new_doc = |rng: &mut Rng| Section {
        label: LABEL,
        parent: rng.below(PARENTS),
        rank: rng.below(6) as i64,
        level: rng.below(7) as i64,
        active: rng.below(2) == 0,
    };
    for _ in 0..80 {
        let id = NodeId::new();
        let doc = new_doc(&mut rng);
        writer.upsert_node(doc.label, id, &doc.record()).unwrap();
        docs.insert(id, doc);
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    let mut pending = false;
    for step in 0..140 {
        let context = format!("seed {seed} step {step}");
        match rng.below(13) {
            0 | 1 => {
                for _ in 0..1 + rng.below(4) {
                    let id = NodeId::new();
                    let doc = new_doc(&mut rng);
                    writer.upsert_node(doc.label, id, &doc.record()).unwrap();
                    docs.insert(id, doc);
                }
                pending = true;
            }
            2 | 3 => {
                // Move a node to another parent (or rank), flushed or not.
                let ids = docs.keys().copied().collect::<Vec<_>>();
                let id = ids[rng.below(ids.len())];
                let doc = docs.get_mut(&id).unwrap();
                if rng.below(3) == 0 {
                    doc.rank = (doc.rank + 1) % 6;
                } else {
                    doc.parent = (doc.parent + 1 + rng.below(PARENTS - 1)) % PARENTS;
                }
                doc.active = !doc.active;
                writer.upsert_node(doc.label, id, &doc.record()).unwrap();
                pending = true;
            }
            4 => {
                // Relabel, either way: the other label shares the property.
                let ids = docs.keys().copied().collect::<Vec<_>>();
                let id = ids[rng.below(ids.len())];
                let doc = docs.get_mut(&id).unwrap();
                doc.label = if doc.label == LABEL { OTHER } else { LABEL };
                writer.upsert_node(doc.label, id, &doc.record()).unwrap();
                pending = true;
            }
            5 => {
                let ids = docs.keys().copied().collect::<Vec<_>>();
                if ids.len() > 30 {
                    let id = ids[rng.below(ids.len())];
                    let doc = docs.remove(&id).unwrap();
                    writer.tombstone_node(doc.label, id).unwrap();
                    pending = true;
                }
            }
            6 => {
                writer.commit_batch().await.unwrap();
                pending = false;
                writer.flush(schema()).await.unwrap();
            }
            7 => {
                if pending {
                    writer.commit_batch().await.unwrap();
                    pending = false;
                }
                writer.compact_l0(&schema()).await.unwrap();
            }
            8 => {
                writer.commit_batch().await.unwrap();
                pending = false;
                writer.flush(schema()).await.unwrap();
                writer.compact_l0(&schema()).await.unwrap();
            }
            9 => {
                writer.commit_batch().await.unwrap();
                pending = false;
                writer.flush(schema()).await.unwrap();
                drop(writer);
                writer = WriterSession::open(store.clone(), paths(&name))
                    .await
                    .unwrap();
            }
            10 if pending => {
                // A write transaction reads its own staged rows.
                assert_exact(
                    &writer.transactional_overlay_snapshot(),
                    &docs,
                    true,
                    &context,
                )
                .await;
            }
            _ => {
                if pending {
                    writer.commit_batch().await.unwrap();
                    pending = false;
                }
                assert_exact(&writer.snapshot(), &docs, false, &context).await;
            }
        }
    }
    writer.commit_batch().await.unwrap();
    assert_exact(
        &writer.snapshot(),
        &docs,
        false,
        &format!("seed {seed} end"),
    )
    .await;
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    assert_exact(
        &writer.snapshot(),
        &docs,
        false,
        &format!("seed {seed} merged"),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_index_route_names_the_same_nodes_as_the_column_read() {
    let _serial = SERIAL.lock().await;
    let (served_before, _) = filter_membership_seeks();
    let cached_before = filter_membership_seek_cache_hits();
    for seed in [3, 11, 42, 2024, 77777] {
        randomized(seed).await;
    }
    let (served, _) = filter_membership_seeks();
    assert!(served > served_before);
    assert!(
        filter_membership_seek_cache_hits() > cached_before,
        "index-built sets were carried or patched instead of seeked again"
    );
}

/// A value whose posting set exceeds the cap declines before any node is
/// looked up, and the column read answers it; smaller values of the same
/// property keep the index route.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_value_over_the_cap_falls_back_to_the_column_read() {
    let _serial = SERIAL.lock().await;
    // The fixed cap alone: no label-relative budget.
    set_filter_membership_seek_population_divisor(Some(0));
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut writer = WriterSession::open(store, paths("membership-seek-cap"))
        .await
        .unwrap();
    // The default cap is 4096 nodes.
    let section = |parent: usize| Section {
        label: LABEL,
        parent,
        rank: 0,
        level: 1,
        active: true,
    };
    let mut docs = BTreeMap::new();
    // The small parents first, flushed: the flush also installs the schema
    // that declares the index.
    for n in 0..100 {
        let id = NodeId::new();
        let doc = section(1 + n % 3);
        writer.upsert_node(LABEL, id, &doc.record()).unwrap();
        docs.insert(id, doc);
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    for _ in 0..4100 {
        let id = NodeId::new();
        let doc = section(0);
        writer.upsert_node(LABEL, id, &doc.record()).unwrap();
        docs.insert(id, doc);
    }
    writer.commit_batch().await.unwrap();
    // The broad parent unflushed, then flushed.
    check_cap(&writer.snapshot(), &docs).await;
    writer.flush(schema()).await.unwrap();
    check_cap(&writer.snapshot(), &docs).await;
    writer.compact_l0(&schema()).await.unwrap();
    check_cap(&writer.snapshot(), &docs).await;
    set_filter_membership_seek_population_divisor(None);
}

/// The budget is the fixed cap lowered to a share of a known label
/// population, never below a floor, and the cap alone when the population is
/// unknown or the share is turned off.
#[test]
fn the_seek_budget_is_a_share_of_a_known_population() {
    assert_eq!(filter_membership_seek_budget(4096, None, 64), 4096);
    assert_eq!(filter_membership_seek_budget(4096, Some(30_086), 0), 4096);
    // A 30 086-node label: 470 candidates, not 4096.
    assert_eq!(filter_membership_seek_budget(4096, Some(30_086), 64), 470);
    // A 411 082-node label: the cap binds.
    assert_eq!(filter_membership_seek_budget(4096, Some(411_082), 64), 4096);
    // Small labels keep the floor.
    assert_eq!(filter_membership_seek_budget(4096, Some(1_000), 64), 256);
    assert_eq!(filter_membership_seek_budget(100, Some(1_000), 64), 100);
}

/// A value admitting more than the label-relative budget reads the columns
/// (counted as a budget decline) and answers the same nodes; a selective
/// value of the same property keeps the index route, flushed and compacted.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_value_over_the_population_budget_reads_the_columns() {
    let _serial = SERIAL.lock().await;
    // A quarter of the label: 1000 nodes allow max(250, 256) = 256.
    set_filter_membership_seek_population_divisor(Some(4));
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut writer = WriterSession::open(store, paths("membership-seek-budget"))
        .await
        .unwrap();
    let section = |parent: usize| Section {
        label: LABEL,
        parent,
        rank: 0,
        level: 1,
        active: true,
    };
    let mut docs = BTreeMap::new();
    for n in 0..1000 {
        let id = NodeId::new();
        // p0: 400 nodes; p1..p3: 200 each.
        let doc = section(if n < 400 { 0 } else { 1 + n % 3 });
        writer.upsert_node(LABEL, id, &doc.record()).unwrap();
        docs.insert(id, doc);
    }
    writer.commit_batch().await.unwrap();
    let broad = map(&[("parentId", string("p0"))]);
    let narrow = map(&[("parentId", string("p1"))]);
    // Nothing flushed yet: the manifest knows no population (the budget then
    // falls back to the fixed cap, see the budget test).
    assert!(writer.snapshot().manifest_label_population(LABEL).is_none());
    // The flush also installs the schema that declares the index.
    writer.flush(schema()).await.unwrap();
    for stage in ["flushed", "compacted"] {
        if stage == "compacted" {
            writer.compact_l0(&schema()).await.unwrap();
        }
        let snapshot = writer.snapshot();
        assert_eq!(
            snapshot.manifest_label_population(LABEL),
            Some(1000),
            "{stage}"
        );
        let budget_before = filter_membership_seek_budget_declines();
        assert_eq!(
            filter_membership_seek_ids_for_tests(&snapshot, LABEL, &broad)
                .await
                .unwrap(),
            None,
            "{stage}: 400 of 1000 nodes exceed the budget"
        );
        assert_eq!(filter_membership_seek_budget_declines(), budget_before + 1);
        assert_eq!(
            filter_membership_ids_for_tests(&snapshot, LABEL, &broad, true)
                .await
                .unwrap(),
            Some(model_ids(&docs, &broad)),
            "{stage}: the column read answers"
        );
        assert_eq!(
            filter_membership_seek_ids_for_tests(&snapshot, LABEL, &narrow)
                .await
                .unwrap(),
            Some(model_ids(&docs, &narrow)),
            "{stage}: 200 nodes stay on the index route"
        );
    }
    set_filter_membership_seek_population_divisor(None);
}

async fn check_cap(snapshot: &Snapshot<'_>, docs: &BTreeMap<NodeId, Section>) {
    let broad = map(&[("parentId", string("p0"))]);
    let (_, declined_before) = filter_membership_seeks();
    assert_eq!(
        filter_membership_seek_ids_for_tests(snapshot, LABEL, &broad)
            .await
            .unwrap(),
        None,
        "4100 nodes exceed the cap"
    );
    let (_, declined) = filter_membership_seeks();
    assert_eq!(declined, declined_before + 1);
    assert_eq!(
        filter_membership_ids_for_tests(snapshot, LABEL, &broad, true)
            .await
            .unwrap()
            .map(|ids| ids.len()),
        Some(4100)
    );
    // Two alternatives that pass the cap together decline too.
    let both = map(&[(
        "parentId",
        RuntimeValue::List(vec![string("p1"), string("p0")]),
    )]);
    assert_eq!(
        filter_membership_seek_ids_for_tests(snapshot, LABEL, &both)
            .await
            .unwrap(),
        None
    );
    // A broad conjunct next to a selective one: the selective one serves,
    // in either order.
    for filter in [
        map(&[
            ("parentId", string("p2")),
            ("rank", RuntimeValue::Integer(0)),
        ]),
        map(&[
            ("rank", RuntimeValue::Integer(0)),
            ("parentId", string("p2")),
        ]),
    ] {
        assert_eq!(
            filter_membership_seek_ids_for_tests(snapshot, LABEL, &filter)
                .await
                .unwrap(),
            Some(model_ids(docs, &filter)),
            "{filter:?}"
        );
    }
}

/// The search legs end to end (see the module comment).
#[cfg(all(feature = "text-index", feature = "vector-index"))]
mod search_legs {
    // `search.bm25`, `search.vector` and `search.hybrid` with a selective
    // equality filter on an indexed, high-cardinality property resolve the
    // filter's membership through the property index instead of reading the
    // filter's column over the whole label. Every result (ids and score bits)
    // must equal the column route's on the same snapshot: flushed, with
    // unflushed creates, moves between values, deletes and relabels, inside a
    // write transaction, and after the flush. Filters with no indexed equality
    // conjunct keep the column route, and a fresh value per statement no longer
    // recomputes a membership set from the columns.

    use std::collections::BTreeMap;
    use std::sync::Arc;

    use namidb_core::id::{NamespaceId, NodeId};
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
    use namidb_core::value::Value as CoreValue;
    use namidb_query::{
        execute, filter_membership_ids_for_tests, filter_membership_paths,
        filter_membership_seek_cache_hits, filter_membership_seeks, lower, optimize, parse,
        set_filter_membership_seek_enabled, Params, RuntimeValue, StatsCatalog,
    };
    use namidb_storage::manifest::{
        TextIndexDescriptor, VectorIndexDescriptor, VectorMetric, VectorQuantization,
    };
    use namidb_storage::{NamespacePaths, NodeWriteRecord, Snapshot, WriterSession};
    use object_store::memory::InMemory;

    const LABEL: &str = "Section";
    const DIM: usize = 4;
    const PARENTS: usize = 30;

    use super::SERIAL;

    fn schema() -> Schema {
        SchemaBuilder::new()
            .label(LabelDef {
                name: LABEL.into(),
                properties: vec![
                    PropertyDef::new("title", DataType::Utf8, true).unwrap(),
                    PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                    PropertyDef::new("parentId", DataType::Utf8, true)
                        .unwrap()
                        .with_indexed(true),
                    PropertyDef::new("level", DataType::Int64, true).unwrap(),
                    PropertyDef::new("active", DataType::Bool, true).unwrap(),
                ],
            })
            .unwrap()
            .build()
    }

    struct Words(u64);

    impl Words {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }

        fn word(&mut self) -> String {
            const TOPICAL: [&str; 6] = ["graph", "storage", "engine", "search", "index", "vector"];
            let pick = self.next() % 40;
            if pick < 6 {
                TOPICAL[pick as usize].to_string()
            } else {
                format!("w{}", pick - 6)
            }
        }

        fn text(&mut self, words: usize) -> String {
            (0..words)
                .map(|_| self.word())
                .collect::<Vec<_>>()
                .join(" ")
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn embedding(&mut self) -> Vec<f32> {
            (0..DIM)
                .map(|_| (self.next() % 1000) as f32 / 1000.0 + 0.01)
                .collect()
        }
    }

    #[derive(Clone)]
    struct Section {
        label: &'static str,
        title: String,
        body: String,
        parent: usize,
        level: i64,
        active: bool,
        embedding: Vec<f32>,
    }

    impl Section {
        fn record(&self) -> NodeWriteRecord {
            let mut properties = BTreeMap::new();
            properties.insert("title".into(), CoreValue::Str(self.title.clone()));
            properties.insert("body".into(), CoreValue::Str(self.body.clone()));
            properties.insert(
                "parentId".into(),
                CoreValue::Str(format!("p{}", self.parent)),
            );
            properties.insert("level".into(), CoreValue::I64(self.level));
            properties.insert("active".into(), CoreValue::Bool(self.active));
            properties.insert("embedding".into(), CoreValue::Vec(self.embedding.clone()));
            NodeWriteRecord {
                properties,
                schema_version: 1,
                ..Default::default()
            }
        }
    }

    struct Model {
        docs: BTreeMap<NodeId, Section>,
        words: Words,
    }

    impl Model {
        fn new_doc(&mut self) -> Section {
            Section {
                label: LABEL,
                title: self.words.text(3),
                body: self.words.text(16),
                parent: self.words.below(PARENTS),
                level: self.words.below(8) as i64,
                active: self.words.below(2) == 0,
                embedding: self.words.embedding(),
            }
        }

        fn write(&mut self, writer: &mut WriterSession, id: NodeId, doc: Section) {
            writer.upsert_node(doc.label, id, &doc.record()).unwrap();
            self.docs.insert(id, doc);
        }

        fn ids(&self) -> Vec<NodeId> {
            self.docs.keys().copied().collect()
        }
    }

    fn paths(name: &str) -> NamespacePaths {
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
    }

    async fn run(snapshot: &Snapshot<'_>, cypher: &str, params: &Params) -> Vec<(NodeId, u64)> {
        let query = parse(cypher).unwrap_or_else(|error| panic!("parse {cypher}: {error:?}"));
        let plan = optimize(lower(&query).unwrap(), &StatsCatalog::empty());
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
                    Some(RuntimeValue::Float(score)) => score.to_bits(),
                    other => panic!("score: {other:?}"),
                };
                (id, score)
            })
            .collect()
    }

    /// The three legs with `filter` (a Cypher map literal), `k` results.
    fn legs(filter: &str, k: usize, text: &str, vector: &[f32]) -> Vec<(String, Params)> {
        let mut params = Params::new();
        params.insert("q".into(), RuntimeValue::String(text.into()));
        params.insert("v".into(), RuntimeValue::Vector(vector.to_vec()));
        [
            format!(
                "CALL search.bm25({{label: '{LABEL}', text_properties: ['title', 'body'], \
                 query: $q, k: {k}, filter: {filter}}}) YIELD node, score RETURN node, score"
            ),
            format!(
                "CALL search.vector({{label: '{LABEL}', property: 'embedding', query: $v, \
                 k: {k}, filter: {filter}}}) YIELD node, score RETURN node, score"
            ),
            format!(
                "CALL search.hybrid({{label: '{LABEL}', query_text: $q, \
                 text_properties: ['title', 'body'], query_vector: $v, \
                 vector_property: 'embedding', k: {k}, filter: {filter}}}) \
                 YIELD node, score RETURN node, score"
            ),
        ]
        .into_iter()
        .map(|cypher| (cypher, params.clone()))
        .collect()
    }

    /// `(filter, the index route serves it)`.
    fn filters(parents: &[usize]) -> Vec<(String, bool)> {
        let mut out = Vec::new();
        for p in parents {
            out.push((format!("{{parentId: 'p{p}'}}"), true));
            out.push((format!("{{parentId: 'p{p}', level: {{lte: 3}}}}"), true));
            out.push((format!("{{parentId: 'p{p}', active: true}}"), true));
        }
        out.push((
            format!("{{parentId: ['p{}', 'p{}']}}", parents[0], parents[1]),
            true,
        ));
        out.push(("{parentId: 'p-none'}".into(), true));
        out.push(("{active: true}".into(), false));
        out.push(("{level: {lte: 4}}".into(), false));
        out
    }

    /// Every leg, filter and `k`: the index route answers exactly like the column
    /// route on `snapshot`.
    async fn assert_parity(snapshot: &Snapshot<'_>, model: &mut Model, context: &str) {
        let parents = [0, 7, 13, 21, 29];
        let mut cases = Vec::new();
        for (filter, indexed) in filters(&parents) {
            for k in [3, 10] {
                for _ in 0..2 {
                    let text = format!("{} {}", model.words.word(), model.words.word());
                    let vector = model.words.embedding();
                    for (cypher, params) in legs(&filter, k, &text, &vector) {
                        cases.push((cypher, params, indexed));
                    }
                }
            }
        }
        // The index route first: the column route caches its sets across
        // statements, and a cached set would answer before the index is asked.
        set_filter_membership_seek_enabled(true);
        let mut served = Vec::with_capacity(cases.len());
        for (cypher, params, indexed) in &cases {
            let (seeks_before, _) = filter_membership_seeks();
            served.push(run(snapshot, cypher, params).await);
            let (seeks, _) = filter_membership_seeks();
            if !*indexed {
                assert_eq!(
                    seeks, seeks_before,
                    "{context}: {cypher} took the index route"
                );
            }
        }
        set_filter_membership_seek_enabled(false);
        for ((cypher, params, _), served) in cases.iter().zip(served) {
            let columns = run(snapshot, cypher, params).await;
            assert_eq!(served, columns, "{context}: {cypher} {params:?}");
        }
        set_filter_membership_seek_enabled(true);
    }

    async fn indexed_corpus(name: &str) -> (WriterSession, Model) {
        let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths(name))
            .await
            .unwrap();
        writer
            .register_text_index(
                TextIndexDescriptor::new(
                    "section_ft".into(),
                    LABEL.into(),
                    vec!["title".into(), "body".into()],
                ),
                false,
            )
            .await
            .unwrap();
        writer
            .register_vector_index(
                VectorIndexDescriptor {
                    name: "section_emb".into(),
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
        let mut model = Model {
            docs: BTreeMap::new(),
            words: Words(19),
        };
        for _ in 0..360 {
            let doc = model.new_doc();
            model.write(&mut writer, NodeId::new(), doc);
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
        writer.compact_l0(&schema()).await.unwrap();
        (writer, model)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn every_leg_answers_like_the_column_route() {
        let _serial = SERIAL.lock().await;
        let (mut writer, mut model) = indexed_corpus("seek-parity").await;
        assert_parity(&writer.snapshot(), &mut model, "flushed").await;

        // Unflushed: creates, moves between parents, deletes, a relabel.
        let ids = model.ids();
        for _ in 0..12 {
            let mut doc = model.new_doc();
            doc.parent = [0, 7, 13][model.words.below(3)];
            model.write(&mut writer, NodeId::new(), doc);
        }
        for id in ids.iter().take(20) {
            let mut doc = model.docs[id].clone();
            doc.parent = [0, 7, 13, 21, 29][model.words.below(5)];
            doc.active = !doc.active;
            model.write(&mut writer, *id, doc);
        }
        for id in ids.iter().skip(20).take(6) {
            let doc = model.docs.remove(id).unwrap();
            writer.tombstone_node(doc.label, *id).unwrap();
        }
        {
            let mut doc = model.docs[&ids[30]].clone();
            doc.label = "Other";
            model.write(&mut writer, ids[30], doc);
        }
        writer.commit_batch().await.unwrap();
        assert_parity(&writer.snapshot(), &mut model, "unflushed").await;

        // A write transaction sees its own staged rows.
        for id in ids.iter().skip(40).take(5) {
            let mut doc = model.docs[id].clone();
            doc.parent = 21;
            model.write(&mut writer, *id, doc);
        }
        let doc = model.docs.remove(&ids[50]).unwrap();
        writer.tombstone_node(doc.label, ids[50]).unwrap();
        assert_parity(
            &writer.transactional_overlay_snapshot(),
            &mut model,
            "transaction",
        )
        .await;
        writer.commit_batch().await.unwrap();

        writer.flush(schema()).await.unwrap();
        assert_parity(&writer.snapshot(), &mut model, "flushed again").await;
        writer.compact_l0(&schema()).await.unwrap();
        assert_parity(&writer.snapshot(), &mut model, "merged").await;
    }

    /// A fresh parent value resolves through the index (once: the other legs
    /// with the same value reuse the cached set) and never recomputes a
    /// membership set from the columns; a filter with no indexed equality
    /// still does.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn fresh_values_never_recompute_a_column_set() {
        let _serial = SERIAL.lock().await;
        set_filter_membership_seek_enabled(true);
        let (writer, mut model) = indexed_corpus("seek-no-recompute").await;
        let snapshot = writer.snapshot();
        let (_, _, _, recomputed_before) = filter_membership_paths();
        let (seeks_before, _) = filter_membership_seeks();
        let mut statements = 0;
        for p in 0..PARENTS {
            let text = model.words.text(2);
            let vector = model.words.embedding();
            for (cypher, params) in legs(&format!("{{parentId: 'p{p}'}}"), 10, &text, &vector) {
                run(&snapshot, &cypher, &params).await;
                statements += 1;
            }
        }
        let (_, _, _, recomputed) = filter_membership_paths();
        let (seeks, _) = filter_membership_seeks();
        assert_eq!(
            recomputed, recomputed_before,
            "no column set was recomputed"
        );
        assert!(
            seeks >= seeks_before + PARENTS as u64,
            "every value resolved through the index ({} seeks, {PARENTS} values)",
            seeks - seeks_before
        );
        assert!(statements > PARENTS);

        let text = model.words.text(2);
        let vector = model.words.embedding();
        for (cypher, params) in legs("{level: {lte: 4}}", 10, &text, &vector) {
            run(&snapshot, &cypher, &params).await;
        }
        let (_, _, _, recomputed) = filter_membership_paths();
        assert!(
            recomputed > recomputed_before,
            "a filter with no indexed equality reads its column"
        );
    }
    /// The legs' answers with the index route on, and how many index seeks
    /// they took.
    async fn served_and_seeks(
        snapshot: &Snapshot<'_>,
        legs: &[(String, Params)],
    ) -> (Vec<Vec<(NodeId, u64)>>, u64, u64) {
        let (before, _) = filter_membership_seeks();
        let hits_before = filter_membership_seek_cache_hits();
        let mut out = Vec::new();
        for (cypher, params) in legs {
            out.push(run(snapshot, cypher, params).await);
        }
        let (after, _) = filter_membership_seeks();
        (
            out,
            after - before,
            filter_membership_seek_cache_hits() - hits_before,
        )
    }

    /// The legs' answers with the index route off (no seek may happen).
    async fn column_answers(
        snapshot: &Snapshot<'_>,
        legs: &[(String, Params)],
    ) -> Vec<Vec<(NodeId, u64)>> {
        set_filter_membership_seek_enabled(false);
        let (before, _) = filter_membership_seeks();
        let mut out = Vec::new();
        for (cypher, params) in legs {
            out.push(run(snapshot, cypher, params).await);
        }
        let (after, _) = filter_membership_seeks();
        set_filter_membership_seek_enabled(true);
        assert_eq!(after, before, "the index route is off");
        out
    }

    /// A set the index route built is kept across statements like a column
    /// set: the same filter again does not seek (a cache hit), a committed
    /// write patches it and a flush or a compaction carries it, still without
    /// a seek, and every answer equals the column route's. With the route off
    /// the kept index set is not used.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_index_set_is_kept_and_carried_like_a_column_set() {
        let _serial = SERIAL.lock().await;
        set_filter_membership_seek_enabled(true);
        let (mut writer, mut model) = indexed_corpus("seek-kept").await;
        let filter = "{parentId: 'p3', level: {lte: 5}}";

        let snapshot = writer.snapshot();
        let text = model.words.text(2);
        let vector = model.words.embedding();
        let first = legs(filter, 10, &text, &vector);
        let (served, seeks, _) = served_and_seeks(&snapshot, &first).await;
        assert!(
            seeks >= 1,
            "the first statement resolves the set through the index"
        );
        let (again, seeks, hits) = served_and_seeks(&snapshot, &first).await;
        assert_eq!(seeks, 0, "the same filter on the same data does not seek");
        assert!(hits >= 1, "it is a cache hit");
        assert_eq!(again, served);
        let text = model.words.text(2);
        let vector = model.words.embedding();
        let other_query = legs(filter, 3, &text, &vector);
        let (other_served, seeks, _) = served_and_seeks(&snapshot, &other_query).await;
        assert_eq!(
            seeks, 0,
            "another query with the same filter reuses the set"
        );
        // The route off: the kept index set is replaced by a column read, and
        // the answers are the same.
        assert_eq!(
            column_answers(&snapshot, &first).await,
            served,
            "kept index set vs columns"
        );
        assert_eq!(column_answers(&snapshot, &other_query).await, other_served);
        drop(snapshot);

        // Build the set through the index again for a value the column
        // passes above did not touch, then change the data under it.
        let filter = "{parentId: 'p5', level: {lte: 5}}";
        let snapshot = writer.snapshot();
        let text = model.words.text(2);
        let vector = model.words.embedding();
        let (_, seeks, _) = served_and_seeks(&snapshot, &legs(filter, 10, &text, &vector)).await;
        assert!(seeks >= 1);
        drop(snapshot);
        let ids = model.ids();
        // A new member, a member moved out, a non-member moved in, a delete.
        let mut doc = model.new_doc();
        doc.parent = 5;
        doc.level = 1;
        model.write(&mut writer, NodeId::new(), doc);
        let member = ids
            .iter()
            .copied()
            .find(|id| model.docs[id].parent == 5 && model.docs[id].level <= 5);
        if let Some(id) = member {
            let mut doc = model.docs[&id].clone();
            doc.parent = 6;
            model.write(&mut writer, id, doc);
        }
        let outsider = ids.iter().copied().find(|id| model.docs[id].parent == 2);
        if let Some(id) = outsider {
            let mut doc = model.docs[&id].clone();
            doc.parent = 5;
            doc.level = 2;
            model.write(&mut writer, id, doc);
        }
        let gone = ids
            .iter()
            .copied()
            .find(|id| model.docs[id].parent == 5 && Some(*id) != member);
        if let Some(id) = gone {
            let doc = model.docs.remove(&id).unwrap();
            writer.tombstone_node(doc.label, id).unwrap();
        }
        writer.commit_batch().await.unwrap();
        // The same filter as a procedure map, for the membership hooks (which
        // neither read nor fill the statement caches when `exact`).
        let filter_value = super::map(&[
            ("parentId", super::string("p5")),
            ("level", super::map(&[("lte", RuntimeValue::Integer(5))])),
        ]);
        let mut last = None;
        for context in ["after writes", "after a flush", "after a compaction"] {
            match context {
                "after a flush" => {
                    writer.flush(schema()).await.unwrap();
                }
                "after a compaction" => {
                    writer.compact_l0(&schema()).await.unwrap();
                }
                _ => {}
            }
            let snapshot = writer.snapshot();
            let text = model.words.text(2);
            let vector = model.words.embedding();
            let legs = legs(filter, 10, &text, &vector);
            let (served, seeks, hits) = served_and_seeks(&snapshot, &legs).await;
            assert_eq!(
                seeks, 0,
                "{context}: the kept set is patched or carried, not seeked again"
            );
            assert!(hits >= 1, "{context}: a cache hit");
            let exact = filter_membership_ids_for_tests(&snapshot, LABEL, &filter_value, true)
                .await
                .unwrap();
            let mut expected: Vec<NodeId> = model
                .docs
                .iter()
                .filter(|(_, d)| d.label == LABEL && d.parent == 5 && d.level <= 5)
                .map(|(id, _)| *id)
                .collect();
            expected.sort_unstable();
            assert_eq!(
                exact.as_deref(),
                Some(expected.as_slice()),
                "{context}: model"
            );
            last = Some((legs, served));
        }
        // Once at the end: a column read with the route off replaces the kept set.
        let (legs, served) = last.unwrap();
        assert_eq!(
            column_answers(&writer.snapshot(), &legs).await,
            served,
            "compacted, vs columns"
        );
    }
}

/// A filtered vector search whose filter has no index and whose members sit
/// far from the query (see the module comment).
#[cfg(feature = "vector-index")]
mod member_scan {
    // `search.vector` with an unindexed range filter admitting ~8% of the
    // label, all of it in a cluster far from the queries: the ANN probe the
    // first round sizes from the filter's selectivity finds none of them, and
    // widening used to run until the exact scan of every node. After one
    // under-filled round the search now ranks exactly the members from the
    // index's codes. Its answers must equal the widening route's (ids, scores
    // to f32 precision), flushed and with unflushed moves into and out of the
    // member set, re-embeddings and deletes; filters the first round fills
    // never take it.

    use std::collections::BTreeMap;
    use std::sync::Arc;

    use namidb_core::id::{NamespaceId, NodeId};
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
    use namidb_core::value::Value as CoreValue;
    use namidb_query::{
        execute, lower, optimize, parse, set_vector_member_scan_enabled, vector_member_scans,
        Params, RuntimeValue, StatsCatalog,
    };
    use namidb_storage::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
    use namidb_storage::{NamespacePaths, NodeWriteRecord, Snapshot, WriterSession};
    use object_store::memory::InMemory;

    use super::SERIAL;

    const LABEL: &str = "Doc";
    const DIM: usize = 16;
    const DOCS: usize = 54_000;

    /// The member probe off for the whole process while it lives (this
    /// test runs on a multi-threaded runtime).
    struct MemberProbeOff;

    impl MemberProbeOff {
        fn new() -> Self {
            use namidb_query::exec::vector_routes::{
                all_but, set_process_switches_for_tests, Switch,
            };
            set_process_switches_for_tests(Some(all_but(&[Switch::MemberProbe])));
            MemberProbeOff
        }
    }

    impl Drop for MemberProbeOff {
        fn drop(&mut self) {
            namidb_query::exec::vector_routes::set_process_switches_for_tests(None);
        }
    }

    fn schema() -> Schema {
        SchemaBuilder::new()
            .label(LabelDef {
                name: LABEL.into(),
                properties: vec![
                    PropertyDef::new("level", DataType::Int64, true).unwrap(),
                    PropertyDef::new("parentId", DataType::Utf8, true)
                        .unwrap()
                        .with_indexed(true),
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

        /// Around `+center` on the first axis (near) or `-center` (far).
        fn embedding(&mut self, far: bool) -> Vec<f32> {
            (0..DIM)
                .map(|axis| {
                    let center = if axis == 0 {
                        if far {
                            -3.0
                        } else {
                            3.0
                        }
                    } else {
                        0.0
                    };
                    center + self.unit()
                })
                .collect()
        }
    }

    fn record(level: i64, parent: usize, embedding: &[f32]) -> NodeWriteRecord {
        let mut properties = BTreeMap::new();
        properties.insert("level".into(), CoreValue::I64(level));
        properties.insert("parentId".into(), CoreValue::Str(format!("p{parent}")));
        properties.insert("embedding".into(), CoreValue::Vec(embedding.to_vec()));
        NodeWriteRecord {
            properties,
            schema_version: 1,
            ..Default::default()
        }
    }

    async fn run(snapshot: &Snapshot<'_>, cypher: &str, params: &Params) -> Vec<(NodeId, f64)> {
        let query = parse(cypher).unwrap();
        let plan = optimize(lower(&query).unwrap(), &StatsCatalog::empty());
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

    fn search(filter: &str, k: usize) -> String {
        format!(
            "CALL search.vector({{label: '{LABEL}', property: 'embedding', query: $v, k: {k}, \
             filter: {filter}}}) YIELD node, score RETURN node, score"
        )
    }

    /// `(filter, the member scan answers it)`.
    /// More members than the exact flat route takes (4096), fewer than the
    /// first round's over-fetch reaches; a selective one and a broad one.
    const FILTERS: [(&str, bool); 4] = [
        ("{level: {lte: 4}}", true),
        ("{level: {lt: 5}}", true),
        ("{level: {lte: 4}, parentId: 'p3'}", false),
        ("{level: {gte: 5}}", false),
    ];

    async fn assert_parity(snapshot: &Snapshot<'_>, rng: &mut Rng, context: &str) {
        let mut cases = Vec::new();
        for (filter, scanned) in FILTERS {
            for k in [10, 50] {
                for _ in 0..2 {
                    let mut params = Params::new();
                    params.insert("v".into(), RuntimeValue::Vector(rng.embedding(false)));
                    cases.push((search(filter, k), params, scanned, k));
                }
            }
        }
        set_vector_member_scan_enabled(true);
        let mut scanned_results = Vec::new();
        for (cypher, params, scanned, _) in &cases {
            let before = vector_member_scans();
            scanned_results.push(run(snapshot, cypher, params).await);
            let took = vector_member_scans() > before;
            if *scanned {
                assert!(took, "{context}: {cypher} did not take the member scan");
            } else {
                assert!(!took, "{context}: {cypher} took the member scan");
            }
        }
        set_vector_member_scan_enabled(false);
        for ((cypher, params, _, k), scanned) in cases.iter().zip(scanned_results) {
            let widened = run(snapshot, cypher, params).await;
            assert_eq!(scanned.len(), widened.len(), "{context}: {cypher} k={k}");
            assert!(scanned.len() == *k || scanned.len() < *k, "{context}");
            for (position, ((left_id, left), (right_id, right))) in
                scanned.iter().zip(&widened).enumerate()
            {
                assert!(
                    (left - right).abs() <= 1e-5 * right.abs().max(1.0),
                    "{context}: {cypher} k={k} rank {position}: score {left} vs {right}"
                );
                // Ids agree except between scores tied to f32 precision.
                if left_id != right_id {
                    let tied = widened
                        .iter()
                        .chain(&scanned)
                        .filter(|(_, score)| (score - left).abs() <= 1e-5 * left.abs().max(1.0))
                        .count();
                    assert!(
                        tied > 2,
                        "{context}: {cypher} k={k} rank {position}: ids differ"
                    );
                }
            }
        }
        set_vector_member_scan_enabled(true);
    }

    /// Document `index`'s NodeId, the same on every run (time-ordered, as
    /// v7 ids are), so every run builds the same index.
    ///
    /// The member scan re-ranks exactly the rows whose RaBitQ estimate,
    /// widened by twice its statistical error bound, reaches the `k`-th best
    /// lower bound, so a larger estimate error drops a true top-`k` member.
    /// With these 16-dimensional vectors that happened in 21 of 57,600
    /// member-scan searches over 1,800 runs with random ids (the 10 checked
    /// were all found with the bound doubled once more). Random ids built a
    /// different index on every run, so this test failed now and then (1 of
    /// 120 runs under load). A bound that cannot fail re-ranked 2 to 10
    /// times as many rows, so the scan keeps the statistical one.
    fn doc_id(index: usize) -> NodeId {
        NodeId::from_uuid(uuid::Uuid::from_u128(
            0x0190_0000_0000_7000_8000_0000_0000_0000 | index as u128,
        ))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn far_members_are_ranked_from_the_codes_like_the_widening_route() {
        let _serial = SERIAL.lock().await;
        // This pins the 3.5.3 member scan; the 3.6 member probe (which would
        // answer these filters first) is covered by exec_vector_filter_routes.
        let _probe_off = MemberProbeOff::new();
        let paths = NamespacePaths::new("tenants", NamespaceId::new("member-scan").unwrap());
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
        let mut rng = Rng(353);
        let mut ids = Vec::with_capacity(DOCS);
        for index in 0..DOCS {
            // One in twelve is a member (level <= 4, 4500 of them), far from
            // the queries.
            let member = index % 12 == 0;
            let level = if member {
                (index % 5) as i64
            } else {
                5 + (index % 7) as i64
            };
            let id = doc_id(index);
            writer
                .upsert_node(
                    LABEL,
                    id,
                    &record(level, index % 40, &rng.embedding(member)),
                )
                .unwrap();
            ids.push((id, member));
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
        writer.compact_l0(&schema()).await.unwrap();
        assert_parity(&writer.snapshot(), &mut rng, "flushed").await;

        // Unflushed: near nodes moved into the member set (and re-embedded far),
        // members moved out, members re-embedded, members deleted.
        // Fewer fresh members than `k`: a delta that fills a round on its own
        // ends the search on the first round, member scan or not.
        let mut moved_in = 0;
        for (position, (id, member)) in ids.iter().enumerate().take(2_400) {
            match (member, position % 4) {
                (false, 1) if moved_in < 8 => {
                    moved_in += 1;
                    writer
                        .upsert_node(LABEL, *id, &record(3, 3, &rng.embedding(true)))
                        .unwrap();
                }
                (true, 0) => {
                    writer
                        .upsert_node(LABEL, *id, &record(9, 3, &rng.embedding(false)))
                        .unwrap();
                }
                (true, _) if position % 5 == 0 => {
                    writer.tombstone_node(LABEL, *id).unwrap();
                }
                (true, _) if moved_in < 8 => {
                    moved_in += 1;
                    writer
                        .upsert_node(LABEL, *id, &record(1, 3, &rng.embedding(true)))
                        .unwrap();
                }
                _ => {}
            }
        }
        writer.commit_batch().await.unwrap();
        assert_parity(&writer.snapshot(), &mut rng, "unflushed").await;

        writer.flush(schema()).await.unwrap();
        assert_parity(&writer.snapshot(), &mut rng, "flushed again").await;
        writer.compact_l0(&schema()).await.unwrap();
        assert_parity(&writer.snapshot(), &mut rng, "merged").await;
    }
}

/// 1000 flushed `LABEL` nodes: `p0` admits 400, `p1`..`p3` 200 each.
async fn speculation_fixture(name: &str) -> (WriterSession, BTreeMap<NodeId, Section>) {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut writer = WriterSession::open(store, paths(name)).await.unwrap();
    let mut docs = BTreeMap::new();
    for n in 0..1000 {
        let id = NodeId::new();
        let doc = Section {
            label: LABEL,
            parent: if n < 400 { 0 } else { 1 + n % 3 },
            rank: (n % 7) as i64,
            level: 1 + (n % 2) as i64,
            active: true,
        };
        writer.upsert_node(LABEL, id, &doc.record()).unwrap();
        docs.insert(id, doc);
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    (writer, docs)
}

fn speculation_pool() -> &'static Arc<QueryMemoryPool> {
    static POOL: std::sync::OnceLock<Arc<QueryMemoryPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| Arc::new(QueryMemoryPool::new(1 << 30)))
}

/// One first sighting of `filter` (the route a search statement takes) under
/// a pooled memory account; the pool must be back at its baseline after.
async fn first_sighting(writer: &WriterSession, filter: &RuntimeValue) -> Option<Vec<NodeId>> {
    let snapshot = writer.snapshot();
    let budget = Arc::new(QueryMemoryBudget::new(256 << 20).with_pool(speculation_pool().clone()));
    let ids = with_query_memory(
        Some(budget.clone()),
        filter_membership_ids_for_tests(&snapshot, LABEL, filter, false),
    )
    .await
    .unwrap();
    drop(budget);
    assert_eq!(
        speculation_pool().reserved_bytes(),
        0,
        "the statement's account (the speculative read's included) is released"
    );
    ids
}

/// On a label small enough for the label-relative budget to bind, the column
/// read starts next to the seek. A seek that declines (one value over the
/// budget, or a later IN alternative that overruns what the earlier ones
/// left) takes the column read's answer; a seek that serves drops the column
/// read. Either way the answer is exact and the memory comes back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_small_label_reads_its_columns_while_the_seek_decides() {
    let _serial = SERIAL.lock().await;
    // 1000 nodes / 4: a budget of max(250, 256) = 256, below the 4096 cap.
    set_filter_membership_seek_population_divisor(Some(4));
    let cases = [
        (
            "one value over the budget",
            map(&[("parentId", string("p0"))]),
            false,
        ),
        (
            "a later alternative overruns the budget",
            map(&[(
                "parentId",
                RuntimeValue::List(vec![string("p1"), string("p0")]),
            )]),
            false,
        ),
        (
            "a value the seek serves",
            map(&[("parentId", string("p2"))]),
            true,
        ),
    ];
    for (case, (context, filter, served)) in cases.into_iter().enumerate() {
        // A store of its own per case: posting lengths an earlier case
        // probed would let the seek's outcome be known without probing,
        // which skips the speculative read (see
        // `known_posting_lengths_decide_without_speculating`).
        let (writer, docs) = speculation_fixture(&format!("membership-speculation-{case}")).await;
        let (used0, dropped0) = filter_membership_seek_speculation();
        let (served0, _) = filter_membership_seeks();
        let budget0 = filter_membership_seek_budget_declines();
        let ids = first_sighting(&writer, &filter).await;
        assert_eq!(ids, Some(model_ids(&docs, &filter)), "{context}: exact");
        let (used, dropped) = filter_membership_seek_speculation();
        let (served_now, _) = filter_membership_seeks();
        if served {
            assert_eq!(
                (used, dropped),
                (used0, dropped0 + 1),
                "{context}: read dropped"
            );
            assert_eq!(served_now, served0 + 1, "{context}: the seek served");
        } else {
            assert_eq!(
                (used, dropped),
                (used0 + 1, dropped0),
                "{context}: read used"
            );
            assert_eq!(
                filter_membership_seek_budget_declines(),
                budget0 + 1,
                "{context}: a budget decline"
            );
        }
    }
    set_filter_membership_seek_population_divisor(None);
}

/// Where the fixed cap binds (a large label, here a cap below the label's
/// share), the routes run one after the other: no column read is started
/// next to the seek, served or declined.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_label_the_cap_bounds_never_speculates() {
    let _serial = SERIAL.lock().await;
    // 1000 nodes / 1 = 1000 > the 300 cap: the cap binds.
    set_filter_membership_seek_population_divisor(Some(1));
    set_filter_membership_seek_cap_for_tests(Some(300));
    let (writer, docs) = speculation_fixture("membership-no-speculation").await;
    let before = filter_membership_seek_speculation();
    for filter in [
        map(&[("parentId", string("p0"))]),
        map(&[("parentId", string("p1"))]),
    ] {
        let ids = first_sighting(&writer, &filter).await;
        assert_eq!(ids, Some(model_ids(&docs, &filter)));
    }
    assert_eq!(
        filter_membership_seek_speculation(),
        before,
        "no speculative read"
    );
    set_filter_membership_seek_cap_for_tests(None);
    set_filter_membership_seek_population_divisor(None);
}

/// A posting length a probe advertised is remembered for the process: a
/// later statement with a different filter sharing the over-budget value
/// declines that value without opening the sidecars again. With
/// `NAMIDB_FILTER_MEMBERSHIP_SPECULATION=on` (3.5.4) the lookup itself
/// declines from the remembered length; by default the seek already skips
/// the conjunct before any lookup.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_known_posting_length_declines_without_probing() {
    let _serial = SERIAL.lock().await;
    set_filter_membership_seek_population_divisor(Some(4));
    for mode in [
        namidb_query::FilterMembershipSpeculation::On,
        namidb_query::FilterMembershipSpeculation::Auto,
    ] {
        namidb_query::set_filter_membership_speculation_for_tests(Some(mode));
        a_known_posting_length_declines_without_probing_in(mode).await;
    }
    namidb_query::set_filter_membership_speculation_for_tests(None);
    set_filter_membership_seek_population_divisor(None);
}

async fn a_known_posting_length_declines_without_probing_in(
    mode: namidb_query::FilterMembershipSpeculation,
) {
    let (writer, docs) =
        speculation_fixture(&format!("membership-posting-memo-{}", mode as u8)).await;
    let first = map(&[("parentId", string("p0"))]);
    let probes0 = namidb_storage::equality_sidecar_probe_stats();
    assert_eq!(
        first_sighting(&writer, &first).await,
        Some(model_ids(&docs, &first))
    );
    let probes1 = namidb_storage::equality_sidecar_probe_stats();
    assert!(probes1.probes > probes0.probes, "the first sighting probes");
    let skipped1 = namidb_query::filter_membership_speculation_skips().seek_conjuncts_skipped;
    // A different filter (its own kept set) that shares parentId = 'p0'.
    let second = map(&[
        ("parentId", string("p0")),
        ("active", RuntimeValue::Bool(true)),
    ]);
    assert_eq!(
        first_sighting(&writer, &second).await,
        Some(model_ids(&docs, &second))
    );
    let probes2 = namidb_storage::equality_sidecar_probe_stats();
    assert_eq!(probes2.probes, probes1.probes, "no sidecar is probed again");
    let skipped = namidb_query::filter_membership_speculation_skips().seek_conjuncts_skipped;
    if mode == namidb_query::FilterMembershipSpeculation::On {
        assert_eq!(
            probes2.memo_declines,
            probes1.memo_declines + 1,
            "declined from the remembered length"
        );
        assert_eq!(skipped, skipped1, "the seek did not skip the conjunct");
    } else {
        assert_eq!(probes2.memo_declines, probes1.memo_declines, "no lookup");
        // `active` has no index: its conjunct is skipped as well.
        assert_eq!(skipped, skipped1 + 2, "the seek skipped both conjuncts");
    }
}

/// 1000 `LABEL` nodes flushed in five SSTs (so a lookup probes five
/// sidecars) on a store whose every read waits 20 ms, so the probes a lookup
/// issues together are in flight together. `p0` admits 400.
async fn five_sst_fixture(name: &str) -> (WriterSession, BTreeMap<NodeId, Section>) {
    use object_store::throttle::{ThrottleConfig, ThrottledStore};
    let store: Arc<dyn ObjectStore> = Arc::new(ThrottledStore::new(
        InMemory::new(),
        ThrottleConfig {
            wait_get_per_call: std::time::Duration::from_millis(20),
            ..ThrottleConfig::default()
        },
    ));
    let mut writer = WriterSession::open(store, paths(name)).await.unwrap();
    let mut docs = BTreeMap::new();
    for n in 0..1000 {
        let id = NodeId::new();
        let doc = Section {
            label: LABEL,
            parent: if n % 5 < 2 { 0 } else { 1 + n % 3 },
            rank: (n % 7) as i64,
            level: 1 + (n % 2) as i64,
            active: true,
        };
        writer.upsert_node(LABEL, id, &doc.record()).unwrap();
        docs.insert(id, doc);
        if n % 200 == 199 {
            writer.commit_batch().await.unwrap();
            writer.flush(schema()).await.unwrap();
        }
    }
    (writer, docs)
}

/// Restores the process-wide load and speculation test hooks on drop, so a
/// failed assertion does not leak a forced level into the next test.
struct LoadHooks {
    guards: Vec<namidb_storage::load::AdmittedRead>,
}

impl LoadHooks {
    /// Pretend the process may use `cpus` CPUs with `admitted` reads running.
    fn new(cpus: usize, admitted: usize) -> Self {
        namidb_storage::load::set_cpus_for_tests(Some(cpus));
        namidb_storage::load::set_enabled_for_tests(Some(true));
        namidb_storage::load::set_cpu_reading_for_tests(None, namidb_storage::load::Pressure::Idle);
        Self {
            guards: (0..admitted)
                .map(|_| namidb_storage::load::AdmittedRead::enter())
                .collect(),
        }
    }
}

impl Drop for LoadHooks {
    fn drop(&mut self) {
        self.guards.clear();
        namidb_storage::load::set_cpus_for_tests(None);
        namidb_storage::load::set_enabled_for_tests(None);
        namidb_storage::load::set_cpu_reading_for_tests(None, namidb_storage::load::Pressure::Idle);
        namidb_query::set_filter_membership_speculation_for_tests(None);
        namidb_storage::set_equality_sidecar_probe_concurrency_for_tests(None);
    }
}

/// With other reads holding every CPU, a first sighting on a small label
/// runs the seek and then the column read in turn, without a speculative
/// read next to the seek: the answer is the same, and the skip is counted.
/// `NAMIDB_LOAD_AWARE=0` (or `NAMIDB_FILTER_MEMBERSHIP_SPECULATION=on`)
/// speculates under the same load, as 3.5.4 did; `off` never speculates.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn speculation_is_skipped_under_load() {
    use namidb_query::{
        filter_membership_speculation_skips, set_filter_membership_speculation_for_tests,
        FilterMembershipSpeculation,
    };
    let _serial = SERIAL.lock().await;
    set_filter_membership_seek_population_divisor(Some(4));
    let over_budget = map(&[("parentId", string("p0"))]);
    // name, load aware, mode, whether the read speculates.
    let cases = [
        ("auto, loaded", true, None, false),
        ("load-aware off", false, None, true),
        ("mode on", true, Some(FilterMembershipSpeculation::On), true),
        (
            "mode off",
            true,
            Some(FilterMembershipSpeculation::Off),
            false,
        ),
    ];
    for (context, aware, mode, speculates) in cases {
        // 4 CPUs, this read and four others: Saturated.
        let _hooks = LoadHooks::new(4, 4);
        namidb_storage::load::set_enabled_for_tests(Some(aware));
        set_filter_membership_speculation_for_tests(mode);
        let (writer, docs) = speculation_fixture(&format!(
            "membership-load-{}",
            context.replace([',', ' '], "-")
        ))
        .await;
        let _admitted = namidb_storage::load::AdmittedRead::enter();
        let (used0, dropped0) = filter_membership_seek_speculation();
        let skips0 = filter_membership_speculation_skips();
        let budget0 = filter_membership_seek_budget_declines();
        assert_eq!(
            first_sighting(&writer, &over_budget).await,
            Some(model_ids(&docs, &over_budget)),
            "{context}: exact"
        );
        let skips = filter_membership_speculation_skips();
        assert_eq!(
            filter_membership_seek_budget_declines(),
            budget0 + 1,
            "{context}: the seek declined on the budget"
        );
        if speculates {
            assert_eq!(
                filter_membership_seek_speculation(),
                (used0 + 1, dropped0),
                "{context}: read used"
            );
            assert_eq!(skips, skips0, "{context}: nothing skipped");
        } else {
            assert_eq!(
                filter_membership_seek_speculation(),
                (used0, dropped0),
                "{context}: no speculative read"
            );
            let (load, off) = match mode {
                Some(FilterMembershipSpeculation::Off) => (0, 1),
                _ => (1, 0),
            };
            assert_eq!(
                (skips.load, skips.off),
                (skips0.load + load, skips0.off + off),
                "{context}: skip counted"
            );
        }
    }
    set_filter_membership_seek_population_divisor(None);
}

/// An idle process lets a lookup probe all five sidecars together; a
/// saturated one keeps two in flight and a busy one half the configured
/// concurrency. The answer is the same each time.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_fanout_scales_with_load() {
    let _serial = SERIAL.lock().await;
    let value = CoreValue::Str(parent(1));
    // (context, cpus, other reads admitted, load aware, configured, peak).
    let cases = [
        ("idle", 8, 0, true, 8, 5),
        ("saturated", 4, 4, true, 8, 2),
        ("busy", 8, 4, true, 8, 4),
        ("busy, concurrency 6", 8, 4, true, 6, 3),
        ("saturated, load-aware off", 4, 4, false, 8, 5),
    ];
    for (case, (context, cpus, others, aware, configured, peak)) in cases.into_iter().enumerate() {
        // A cold store per case: cached sidecar pages would let probes
        // complete without waiting, never overlapping.
        let (writer, docs) = five_sst_fixture(&format!("membership-probe-fanout-{case}")).await;
        let snapshot = writer.snapshot();
        let model = model_ids(&docs, &map(&[("parentId", string("p1"))]));
        let hooks = LoadHooks::new(cpus, others);
        namidb_storage::load::set_enabled_for_tests(Some(aware));
        namidb_storage::set_equality_sidecar_probe_concurrency_for_tests(Some(configured));
        let _admitted = namidb_storage::load::AdmittedRead::enter();
        let reduced0 = namidb_storage::equality_sidecar_probe_stats().fanout_reduced;
        namidb_storage::equality_sidecar_probe_peak_for_tests();
        let mut ids = snapshot
            .indexed_node_ids_by_property_value_capped(LABEL, "parentId", &value, 4096)
            .await
            .unwrap()
            .expect("served");
        ids.sort_unstable();
        assert_eq!(
            namidb_storage::equality_sidecar_probe_peak_for_tests(),
            peak,
            "{context}: probes in flight"
        );
        let reduced = namidb_storage::equality_sidecar_probe_stats().fanout_reduced;
        assert_eq!(
            reduced - reduced0,
            u64::from(peak < 5),
            "{context}: a narrowed fan-out is counted"
        );
        assert_eq!(ids, model, "{context}: exact");
        drop(hooks);
    }
}

/// Once this process knows a filter's posting lengths, a first sighting on
/// a small label does not speculate: a seek the lengths show serving runs
/// alone, and one they show declining skips its probes and the column read
/// runs at once. Both answers stay exact; `on` (3.5.4) still speculates.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn known_posting_lengths_decide_without_speculating() {
    use namidb_query::{
        filter_membership_speculation_skips, set_filter_membership_speculation_for_tests,
        FilterMembershipSpeculation,
    };
    let _serial = SERIAL.lock().await;
    let _hooks = LoadHooks::new(64, 0);
    set_filter_membership_seek_population_divisor(Some(4));
    // Without partitions (3.8): the speculative column read of the first
    // sighting would leave a partition of `parentId` that answers every
    // later value without a seek; this test pins down the seek's own
    // decisions.
    namidb_query::set_filter_membership_builds_for_tests(None, Some(0), 0);
    for mode in [
        FilterMembershipSpeculation::Auto,
        FilterMembershipSpeculation::On,
    ] {
        set_filter_membership_speculation_for_tests(Some(mode));
        let (writer, docs) = speculation_fixture(&format!("membership-known-{}", mode as u8)).await;
        let _admitted = namidb_storage::load::AdmittedRead::enter();
        // Cold: p0 (400, over the 256 budget) and p2 (200) are probed once,
        // each next to a speculative read.
        for filter in [
            map(&[("parentId", string("p0"))]),
            map(&[("parentId", string("p2"))]),
        ] {
            let (used0, dropped0) = filter_membership_seek_speculation();
            assert_eq!(
                first_sighting(&writer, &filter).await,
                Some(model_ids(&docs, &filter))
            );
            let (used, dropped) = filter_membership_seek_speculation();
            assert_eq!(
                used + dropped,
                used0 + dropped0 + 1,
                "{mode:?}: cold speculates"
            );
        }
        // Warm lengths, new filters (sets of their own).
        let cases = [
            (
                "known to decline",
                map(&[
                    ("parentId", string("p0")),
                    ("active", RuntimeValue::Bool(true)),
                ]),
                false,
            ),
            (
                "known to serve",
                map(&[
                    ("parentId", string("p2")),
                    ("active", RuntimeValue::Bool(true)),
                ]),
                true,
            ),
            (
                "an IN alternative known to overrun",
                map(&[(
                    "parentId",
                    RuntimeValue::List(vec![string("p1"), string("p0")]),
                )]),
                false,
            ),
        ];
        for (context, filter, serves) in cases {
            let speculation0 = filter_membership_seek_speculation();
            let skips0 = filter_membership_speculation_skips();
            let probes0 = namidb_storage::equality_sidecar_probe_stats().probes;
            let (served0, _) = filter_membership_seeks();
            assert_eq!(
                first_sighting(&writer, &filter).await,
                Some(model_ids(&docs, &filter)),
                "{mode:?} {context}: exact"
            );
            let speculation = filter_membership_seek_speculation();
            let skips = filter_membership_speculation_skips();
            let probes = namidb_storage::equality_sidecar_probe_stats().probes;
            assert_eq!(
                filter_membership_seeks().0,
                served0 + u64::from(serves),
                "{mode:?} {context}: served"
            );
            if mode == FilterMembershipSpeculation::On {
                assert_eq!(
                    speculation.0 + speculation.1,
                    speculation0.0 + speculation0.1 + 1,
                    "on {context}: speculates as 3.5.4"
                );
                continue;
            }
            assert_eq!(speculation, speculation0, "{context}: no speculative read");
            if serves {
                assert_eq!(
                    skips.known_serves,
                    skips0.known_serves + 1,
                    "{context}: counted"
                );
            } else {
                assert_eq!(
                    skips.known_declines,
                    skips0.known_declines + 1,
                    "{context}: counted"
                );
                // An unindexed `active` conjunct is skipped as well.
                let conjuncts = match &filter {
                    RuntimeValue::Map(m) => m.len() as u64,
                    _ => unreachable!(),
                };
                assert_eq!(
                    skips.seek_conjuncts_skipped,
                    skips0.seek_conjuncts_skipped + conjuncts,
                    "{context}: every conjunct is skipped"
                );
                assert_eq!(probes, probes0, "{context}: nothing probed");
            }
        }
    }
    set_filter_membership_speculation_for_tests(None);
    set_filter_membership_seek_population_divisor(None);
    namidb_query::set_filter_membership_builds_for_tests(None, None, 0);
}

/// A capped lookup whose first posting alone exceeds the cap declines on
/// that probe: with one probe in flight at a time, one of five sidecars is
/// opened, and the length it advertised is remembered. With the early
/// decline off (3.5.4) all five are probed, for the same answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn early_decline_stops_remaining_probes() {
    let _serial = SERIAL.lock().await;
    let _hooks = LoadHooks::new(64, 0);
    namidb_storage::set_equality_sidecar_probe_concurrency_for_tests(Some(1));
    for (early, probed) in [(true, 1), (false, 5)] {
        namidb_storage::set_equality_sidecar_early_decline_for_tests(Some(early));
        let (writer, _docs) = five_sst_fixture(&format!("membership-early-decline-{early}")).await;
        let snapshot = writer.snapshot();
        let value = CoreValue::Str(parent(0));
        let stats0 = namidb_storage::equality_sidecar_probe_stats();
        // p0 holds 80 of each SST's 200 rows: one posting is over a cap of 50.
        assert_eq!(
            snapshot
                .indexed_node_ids_by_property_value_capped(LABEL, "parentId", &value, 50)
                .await
                .unwrap(),
            None,
            "declined"
        );
        let stats = namidb_storage::equality_sidecar_probe_stats();
        assert_eq!(
            stats.probes - stats0.probes,
            probed,
            "early {early}: probes"
        );
        assert_eq!(
            stats.early_declines - stats0.early_declines,
            u64::from(early),
            "early {early}: counted"
        );
        let bound = snapshot.equality_posting_bound(LABEL, "parentId", &value);
        if early {
            assert_eq!(
                bound,
                namidb_storage::PostingBound::AtLeast(80),
                "one length is remembered"
            );
        } else {
            assert_eq!(bound, namidb_storage::PostingBound::Known(400));
        }
    }
    namidb_storage::set_equality_sidecar_early_decline_for_tests(None);
}

/// Differential: with probes arriving in any order and the early decline
/// on, every lookup (capped or not, served or declined, over unflushed rows
/// too) answers exactly what one probe at a time in manifest order with no
/// early decline (3.5.4) answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn served_lookups_are_unchanged_with_unordered_probes() {
    let _serial = SERIAL.lock().await;
    let _hooks = LoadHooks::new(64, 0);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut writer = WriterSession::open(store, paths("membership-unordered"))
        .await
        .unwrap();
    let mut rng = Rng(0x005e_ed1b);
    let mut ids = Vec::new();
    for round in 0..6 {
        for _ in 0..300 {
            // New nodes, and moves of earlier ones (overlapping versions).
            let id = if !ids.is_empty() && rng.below(3) == 0 {
                ids[rng.below(ids.len())]
            } else {
                let id = NodeId::new();
                ids.push(id);
                id
            };
            let doc = Section {
                label: LABEL,
                parent: rng.below(PARENTS),
                rank: rng.below(7) as i64,
                level: 1,
                active: true,
            };
            writer.upsert_node(LABEL, id, &doc.record()).unwrap();
        }
        writer.commit_batch().await.unwrap();
        if round < 5 {
            writer.flush(schema()).await.unwrap();
        }
    }
    let snapshot = writer.snapshot();
    let values: Vec<CoreValue> = (0..PARENTS)
        .map(|n| CoreValue::Str(parent(n)))
        .chain([CoreValue::Str("p-none".into())])
        .collect();
    async fn answers(
        snapshot: &Snapshot<'_>,
        values: &[CoreValue],
    ) -> Vec<(Option<Vec<NodeId>>, Vec<Option<Vec<NodeId>>>)> {
        let mut out = Vec::new();
        for value in values {
            let mut uncapped = snapshot
                .indexed_node_ids_by_property_value_capped(LABEL, "parentId", value, usize::MAX)
                .await
                .unwrap();
            if let Some(ids) = uncapped.as_mut() {
                ids.sort_unstable();
            }
            let mut capped = Vec::new();
            for cap in [0, 1, 50, 150, 220, 400] {
                let mut ids = snapshot
                    .indexed_node_ids_by_property_value_capped(LABEL, "parentId", value, cap)
                    .await
                    .unwrap();
                if let Some(ids) = ids.as_mut() {
                    ids.sort_unstable();
                }
                capped.push(ids);
            }
            out.push((uncapped, capped));
        }
        out
    }
    namidb_storage::set_equality_sidecar_probe_concurrency_for_tests(Some(1));
    namidb_storage::set_equality_sidecar_early_decline_for_tests(Some(false));
    let old = answers(&snapshot, &values).await;
    for concurrency in [2, 8] {
        namidb_storage::set_equality_sidecar_probe_concurrency_for_tests(Some(concurrency));
        namidb_storage::set_equality_sidecar_early_decline_for_tests(Some(true));
        assert_eq!(
            answers(&snapshot, &values).await,
            old,
            "{concurrency} probes in flight, early decline"
        );
    }
    assert!(
        old.iter()
            .any(|(_, capped)| capped.iter().any(Option::is_some))
            && old
                .iter()
                .any(|(_, capped)| capped.iter().any(Option::is_none)),
        "the caps both serve and decline"
    );
    namidb_storage::set_equality_sidecar_early_decline_for_tests(None);
}

/// A column read whose data is already in memory never waits on I/O, so
/// without cooperative yields it decodes a whole label in one poll and a
/// read racing it on the same thread (the seek of a first sighting) sees
/// its own completed fetches only afterwards. With the default 2 ms slice
/// the read gives the thread back between SSTs, batches and row chunks:
/// its longest poll shrinks, the visit is complete either way.
#[tokio::test(flavor = "current_thread")]
async fn cooperative_yields_bound_the_longest_poll() {
    use std::future::Future;
    let _serial = SERIAL.lock().await;
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut writer = WriterSession::open(store, paths("membership-yields"))
        .await
        .unwrap();
    let mut rng = Rng(0x41e1d);
    let total = 24_000;
    for n in 0..total {
        let doc = Section {
            label: LABEL,
            parent: rng.below(PARENTS),
            rank: rng.below(7) as i64,
            level: 1 + rng.below(3) as i64,
            active: n % 2 == 0,
        };
        writer
            .upsert_node(LABEL, NodeId::new(), &doc.record())
            .unwrap();
        if n % 6_000 == 5_999 {
            writer.commit_batch().await.unwrap();
            writer.flush(schema()).await.unwrap();
        }
    }
    let snapshot = writer.snapshot();
    let projection = vec!["parentId".to_string(), "level".to_string()];
    // (longest poll, polls, rows) of one visit under the current slice.
    async fn visit(
        snapshot: &Snapshot<'_>,
        projection: &[String],
    ) -> (std::time::Duration, usize, usize) {
        let mut rows = 0usize;
        let mut read = Box::pin(
            snapshot.visit_label_with_projection::<_, namidb_storage::Error>(
                LABEL,
                projection,
                |view| {
                    // A little per-row work, like a filter evaluation.
                    rows += usize::from(view.properties.contains_key("parentId"));
                    Ok(())
                },
            ),
        );
        let mut longest = std::time::Duration::ZERO;
        let mut polls = 0;
        std::future::poll_fn(|cx| {
            let started = std::time::Instant::now();
            let output = read.as_mut().poll(cx);
            longest = longest.max(started.elapsed());
            polls += 1;
            output
        })
        .await
        .unwrap();
        drop(read);
        (longest, polls, rows)
    }
    // Warm every cache first, so no read below waits on the store.
    namidb_storage::cancel::set_cooperative_slice_for_tests(Some(0));
    visit(&snapshot, &projection).await;
    let (off_longest, off_polls, off_rows) = visit(&snapshot, &projection).await;
    namidb_storage::cancel::set_cooperative_slice_for_tests(Some(2_000));
    let yields0 = namidb_storage::cancel::cooperative_yields();
    let (on_longest, on_polls, on_rows) = visit(&snapshot, &projection).await;
    let yields = namidb_storage::cancel::cooperative_yields() - yields0;
    namidb_storage::cancel::set_cooperative_slice_for_tests(None);
    eprintln!(
        "yields off: longest poll {off_longest:?} over {off_polls} polls; \
         on: {on_longest:?} over {on_polls} polls, {yields} yields"
    );
    assert_eq!(off_rows, total);
    assert_eq!(on_rows, total, "the visit is complete with yields");
    assert!(yields > 0 && on_polls > off_polls, "the read yielded");
    assert!(
        on_longest * 2 < off_longest,
        "yields shorten the longest poll: {on_longest:?} vs {off_longest:?}"
    );
}

/// An IN conjunct is looked up as one lookup for all its values: each of
/// the five sidecars is probed once (not once per value), and the answer is
/// the per-value one, for served and declined lists, numbers that share a
/// posting, repeated values and unflushed rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_in_conjunct_probes_each_sidecar_once() {
    use namidb_query::{
        filter_membership_seek_multi_value_lookups,
        set_filter_membership_seek_multi_value_for_tests,
    };
    let _serial = SERIAL.lock().await;
    let _hooks = LoadHooks::new(64, 0);
    // Only the fixed cap bounds the seek (no share of the label), so every
    // list below fits it and is served.
    set_filter_membership_seek_population_divisor(Some(0));
    let (mut writer, mut docs) = five_sst_fixture("membership-multi-value").await;
    // A few unflushed rows, and moves of flushed ones.
    let moved: Vec<NodeId> = docs.keys().copied().step_by(97).collect();
    for (n, id) in moved.into_iter().enumerate() {
        let doc = docs.get_mut(&id).unwrap();
        doc.parent = 4 + n % 3;
        writer.upsert_node(LABEL, id, &doc.record()).unwrap();
    }
    for n in 0..20 {
        let id = NodeId::new();
        let doc = Section {
            label: LABEL,
            parent: 5 + n % 2,
            rank: 3,
            level: 1,
            active: true,
        };
        writer.upsert_node(LABEL, id, &doc.record()).unwrap();
        docs.insert(id, doc);
    }
    writer.commit_batch().await.unwrap();
    let snapshot = writer.snapshot();
    let list = |values: &[&str]| {
        map(&[(
            "parentId",
            RuntimeValue::List(values.iter().map(|v| string(v)).collect()),
        )])
    };
    let filters = [
        list(&["p1", "p4"]),
        list(&["p4", "p5", "p6", "p-none"]),
        list(&["p1", "p2"]),
        list(&["p0", "p1"]),
        map(&[(
            "parentId",
            RuntimeValue::List(vec![string("p5"), string("p5")]),
        )]),
        map(&[(
            "rank",
            RuntimeValue::List(vec![
                RuntimeValue::Integer(3),
                RuntimeValue::Float(3.0),
                RuntimeValue::Integer(5),
            ]),
        )]),
        map(&[
            ("parentId", list_values(&["p4", "p6"])),
            ("active", RuntimeValue::Bool(true)),
        ]),
    ];
    fn list_values(values: &[&str]) -> RuntimeValue {
        RuntimeValue::List(values.iter().map(|v| string(v)).collect())
    }
    for filter in &filters {
        set_filter_membership_seek_multi_value_for_tests(Some(false));
        let per_value = filter_membership_seek_ids_for_tests(&snapshot, LABEL, filter)
            .await
            .unwrap();
        set_filter_membership_seek_multi_value_for_tests(Some(true));
        let lookups0 = filter_membership_seek_multi_value_lookups();
        let stats0 = namidb_storage::equality_sidecar_probe_stats();
        let multi = filter_membership_seek_ids_for_tests(&snapshot, LABEL, filter)
            .await
            .unwrap();
        let stats = namidb_storage::equality_sidecar_probe_stats();
        assert_eq!(
            filter_membership_seek_multi_value_lookups(),
            lookups0 + 1,
            "{filter:?}: one multi-value lookup"
        );
        assert!(
            stats.probes - stats0.probes <= 5,
            "{filter:?}: each sidecar probed at most once ({} probes)",
            stats.probes - stats0.probes
        );
        let model = model_ids(&docs, filter);
        if let Some(ids) = &multi {
            assert_eq!(ids, &model, "{filter:?}: multi-value exact");
        }
        if let Some(ids) = &per_value {
            assert_eq!(ids, &model, "{filter:?}: per-value exact");
        }
        // The fixed cap (4096) admits every list here.
        assert!(multi.is_some(), "{filter:?}: served");
        assert_eq!(
            multi.is_some(),
            per_value.is_some(),
            "{filter:?}: same route"
        );
    }
    // Over a budget: p0 (400 + moves) and p1 together exceed 500, each alone
    // does not. One lookup declines on the sum.
    set_filter_membership_seek_cap_for_tests(Some(500));
    set_filter_membership_seek_multi_value_for_tests(Some(true));
    let declined = filter_membership_seek_ids_for_tests(&snapshot, LABEL, &list(&["p0", "p1"]))
        .await
        .unwrap();
    assert_eq!(declined, None, "declined on the summed postings");
    set_filter_membership_seek_cap_for_tests(None);
    set_filter_membership_seek_multi_value_for_tests(None);
    set_filter_membership_seek_population_divisor(None);
}

/// Inside a write transaction (whose overlay answers per value), the
/// multi-value lookup looks the values up in turn: same answer as the
/// per-value seek, staged rows included.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_in_conjunct_in_a_write_transaction_is_exact() {
    use namidb_query::set_filter_membership_seek_multi_value_for_tests;
    let _serial = SERIAL.lock().await;
    // Only the fixed cap bounds the seek, so both values fit it.
    set_filter_membership_seek_population_divisor(Some(0));
    let (mut writer, mut docs) = speculation_fixture("membership-multi-value-tx").await;
    let id = NodeId::new();
    let doc = Section {
        label: LABEL,
        parent: 2,
        rank: 1,
        level: 1,
        active: true,
    };
    writer.upsert_node(LABEL, id, &doc.record()).unwrap();
    docs.insert(id, doc);
    let snapshot = writer.transactional_overlay_snapshot();
    let filter = map(&[(
        "parentId",
        RuntimeValue::List(vec![string("p2"), string("p3")]),
    )]);
    for multi in [false, true] {
        set_filter_membership_seek_multi_value_for_tests(Some(multi));
        assert_eq!(
            filter_membership_seek_ids_for_tests(&snapshot, LABEL, &filter)
                .await
                .unwrap(),
            Some(model_ids(&docs, &filter)),
            "multi-value {multi}"
        );
    }
    set_filter_membership_seek_multi_value_for_tests(None);
    set_filter_membership_seek_population_divisor(None);
}

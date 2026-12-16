//! 3.7 S7: slimmer manifest bodies with no format change.
//!
//! - Adjacent proven-empty event ranges are merged whenever a search state
//!   changes. The same workload with merging off (3.6 behaviour) and on
//!   gives the same search answers, the same events and the same segments
//!   after every flush and compaction; only the range lists are shorter.
//! - A flush rebased onto a concurrent search compaction, and a base
//!   compaction installed over flushes that merged into its captured last
//!   range, both install (the coverage-superset checks) and answer exactly.
//! - A namespace moves between the 3.6 layout and the merged one in both
//!   directions (an older writer appends to a merged list).
//! - The bloat shape (many flushes that leave the indexes unchanged, no delta
//!   segments) shrinks to the predicted size.
//! - Commits and flushes make the same requests in the same rounds.
#![cfg(all(feature = "vector-index", feature = "text-index"))]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::{
    Manifest, TextIndexDescriptor, VectorIndexDescriptor, VectorMetric, VectorQuantization,
};
use namidb_storage::manifest_slim::{
    event_set, merge_adjacent_ranges, set_merge_empty_ranges_override, set_stat_string_cap_override,
};
use namidb_storage::search_lsm::{decode_search_barrier, validate_search_lsm, SearchEventRange};
use namidb_storage::{BackgroundFlushInstall, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

const DIM: u32 = 8;
const K: usize = 4;

/// The switches are process-wide: tests that set them run one at a time.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn init() {
    // Every search compaction that is due rebuilds the base, so base
    // compactions (the path whose rebase changed) run often.
    std::env::set_var("NAMIDB_SEARCH_LSM_BASE_COMPACT_BYTES", "1");
}

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![
                PropertyDef::new("embedding", DataType::FloatVector { dim: DIM }, true).unwrap(),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                PropertyDef::new("ordinal", DataType::Int64, true).unwrap(),
            ],
        })
        .unwrap()
        .label(LabelDef {
            name: "Event".into(),
            properties: vec![
                PropertyDef::new("note", DataType::Utf8, true).unwrap(),
                PropertyDef::new("n", DataType::Int64, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

fn node(kind: u8, n: u64) -> NodeId {
    let mut bytes = [0u8; 16];
    bytes[0] = kind;
    bytes[8..].copy_from_slice(&n.to_be_bytes());
    NodeId::from_uuid(uuid::Uuid::from_bytes(bytes))
}

fn embedding(ordinal: u64, version: u64) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM as usize];
    let phase = (ordinal * 37 + version * 101) % 997;
    v[0] = 1.0;
    v[1] = (phase as f32) / 997.0;
    v[2] = ((ordinal % 13) as f32) / 13.0;
    v[3] = ((version % 7) as f32) / 7.0;
    v
}

fn doc(ordinal: u64, version: u64) -> NodeWriteRecord {
    let body = if (ordinal + version).is_multiple_of(3) {
        format!("alpha content {ordinal} v{version}")
    } else {
        format!("plain content {ordinal} v{version}")
    };
    NodeWriteRecord {
        properties: BTreeMap::from([
            (
                "embedding".to_string(),
                CoreValue::Vec(embedding(ordinal, version)),
            ),
            ("body".to_string(), CoreValue::Str(body)),
            ("ordinal".to_string(), CoreValue::I64(ordinal as i64)),
        ]),
        schema_version: 1,
        ..Default::default()
    }
}

/// A row no search index covers: its flush proves every index's event
/// empty. The note is long and non-ASCII, as text properties often are.
fn event(n: u64) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([
            (
                "note".to_string(),
                CoreValue::Str(format!(
                    "{n:06} señal recibida — {} 😀 {}",
                    "registro de auditoría ".repeat(6),
                    n * 7
                )),
            ),
            ("n".to_string(), CoreValue::I64(n as i64)),
        ]),
        schema_version: 1,
        ..Default::default()
    }
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

async fn open_indexed(
    store: Arc<dyn ObjectStore>,
    ns: &NamespacePaths,
    docs: u64,
) -> WriterSession {
    let mut writer = WriterSession::open(store, ns.clone()).await.unwrap();
    writer
        .register_vector_index(
            VectorIndexDescriptor {
                name: "doc_emb".into(),
                label: "Doc".into(),
                property: "embedding".into(),
                dim: DIM,
                metric: VectorMetric::Cosine,
                r: 16,
                l_build: 32,
                alpha: 1.2,
                quantization: VectorQuantization::None,
            },
            false,
        )
        .await
        .unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
            false,
        )
        .await
        .unwrap();
    for ordinal in 0..docs {
        writer
            .upsert_node("Doc", node(1, ordinal), &doc(ordinal, 0))
            .unwrap();
    }
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    writer
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na = a.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
    dot / (na * nb)
}

/// Native search answers (with scores, rendered exactly), checked against
/// an oracle computed from the same snapshot. Panics if an index stopped
/// serving natively: a state whose barrier did not match would fall back.
async fn answers(writer: &WriterSession) -> String {
    let snapshot = writer.snapshot();
    let rows = snapshot.scan_label("Doc").await.unwrap();
    let probe = embedding(0, 0);
    let mut scored = Vec::new();
    let mut alpha = BTreeSet::new();
    for row in &rows {
        if let Some(CoreValue::Vec(e)) = row.properties.get("embedding") {
            scored.push((row.id, cosine(e, &probe)));
        }
        if let Some(CoreValue::Str(text)) = row.properties.get("body") {
            if text.split_whitespace().any(|token| token == "alpha") {
                alpha.insert(row.id);
            }
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let margin_ok = scored
        .get(K - 1)
        .zip(scored.get(K))
        .is_none_or(|(kth, next)| kth.1 - next.1 > 1e-6);
    let (vector, _) = snapshot
        .try_vector_search_with_point_count("doc_emb", &probe, K, 64)
        .await
        .unwrap()
        .expect("the vector index serves natively");
    if margin_ok {
        let got: Vec<NodeId> = vector.iter().map(|(id, _)| *id).collect();
        let want: Vec<NodeId> = scored.iter().take(K).map(|(id, _)| *id).collect();
        assert_eq!(got, want, "vector top-{K} matches the oracle");
    }
    let text = snapshot
        .text_search(
            "doc_ft",
            "Doc",
            &namidb_storage::text::parse_query("alpha"),
            None,
        )
        .await
        .unwrap()
        .expect("the text index serves natively");
    let got: BTreeSet<NodeId> = text.iter().map(|(id, _)| *id).collect();
    assert_eq!(
        got, alpha,
        "text matches are the snapshot's alpha documents"
    );
    let mut text = text;
    text.sort_by_key(|a| a.0);
    format!("{vector:?}|{text:?}")
}

/// Per index: (name, events proved empty, next event, segments, coverage).
type Shape = Vec<(String, Vec<SearchEventRange>, u64, usize, usize)>;

/// Validate the committed manifest, its barriers (each must decode to its
/// state exactly) and, when merging, that no two ranges touch.
async fn check(
    writer: &WriterSession,
    store: &Arc<dyn ObjectStore>,
    ns: &NamespacePaths,
    merged: bool,
) -> Shape {
    let manifest: Manifest = (*writer.snapshot().manifest().manifest).clone();
    validate_search_lsm(&manifest).unwrap();
    let prefix = ns.namespace_prefix().as_ref().to_string();
    let mut shape = Vec::new();
    for state in &manifest.search_lsm {
        let barrier_id = state
            .compat_barrier_sst_id
            .expect("active state has a barrier");
        let descriptor = manifest
            .ssts
            .iter()
            .find(|d| d.id == barrier_id)
            .expect("barrier descriptor");
        let body = store
            .get(&Path::from(format!("{prefix}/{}", descriptor.path)))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(
            &decode_search_barrier(&body).unwrap(),
            state,
            "{}: the barrier binds the committed state",
            state.index_name
        );
        if merged {
            assert!(
                state
                    .proven_empty_event_ranges
                    .windows(2)
                    .all(|pair| pair[0].end < pair[1].start),
                "{}: merged ranges never touch: {:?}",
                state.index_name,
                state.proven_empty_event_ranges
            );
        }
        shape.push((
            state.index_name.clone(),
            event_set(&state.proven_empty_event_ranges),
            state.next_event_seq,
            state.segments.len(),
            state.coverage.len(),
        ));
    }
    shape.sort_by(|a, b| a.0.cmp(&b.0));
    shape
}

fn ranges(writer: &WriterSession) -> usize {
    writer
        .snapshot()
        .manifest()
        .manifest
        .search_lsm
        .iter()
        .map(|state| state.proven_empty_event_ranges.len())
        .sum()
}

fn body_len(writer: &WriterSession) -> usize {
    serde_json::to_vec(&*writer.snapshot().manifest().manifest)
        .unwrap()
        .len()
}

/// One round: `empty` flushes that touch no indexed row, then a flush of
/// real changes (updates, deletes, inserts), and a compaction every third
/// round.
async fn round(writer: &mut WriterSession, r: u64, empty: u64, events: &mut u64) {
    for _ in 0..empty {
        writer
            .upsert_node("Event", node(2, *events), &event(*events))
            .unwrap();
        *events += 1;
        writer.flush(schema()).await.unwrap();
    }
    for slot in 0..4u64 {
        let target = (r * 17 + slot * 7) % 120;
        writer
            .upsert_node("Doc", node(1, target), &doc(target, r))
            .unwrap();
    }
    writer
        .tombstone_node("Doc", node(1, (r * 29) % 120))
        .unwrap();
    for slot in 0..2u64 {
        let ordinal = 1000 + r * 2 + slot;
        writer
            .upsert_node("Doc", node(1, ordinal), &doc(ordinal, r))
            .unwrap();
    }
    writer.flush(schema()).await.unwrap();
    if r % 3 == 2 {
        writer.compact_l0(&schema()).await.unwrap();
    }
}

/// The same workload with merging off (3.6) and on: identical answers,
/// events and segments after every round; merged lists never longer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn merging_changes_no_answer_event_or_segment() {
    let _serial = SERIAL.lock().await;
    init();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());

    let mut runs = Vec::new();
    for merged in [false, true] {
        set_merge_empty_ranges_override(Some(merged));
        let ns = paths(if merged { "s7-diff-on" } else { "s7-diff-off" });
        let mut writer = open_indexed(store.clone(), &ns, 120).await;
        let mut events = 0;
        let mut trace = Vec::new();
        for r in 0..12u64 {
            round(&mut writer, r, 6, &mut events).await;
            trace.push((
                answers(&writer).await,
                check(&writer, &store, &ns, merged).await,
                ranges(&writer),
                body_len(&writer),
            ));
        }
        runs.push(trace);
    }
    set_merge_empty_ranges_override(None);
    let (off, on) = (&runs[0], &runs[1]);
    for (r, (a, b)) in off.iter().zip(on).enumerate() {
        assert_eq!(a.0, b.0, "round {r}: answers differ");
        assert_eq!(a.1, b.1, "round {r}: events, frontiers or segments differ");
        assert!(
            b.2 <= a.2,
            "round {r}: merged list longer ({} > {})",
            b.2,
            a.2
        );
    }
    // Summed over the rounds (a round that ends in a base compaction leaves
    // no proven-empty range on either side).
    type Trace = Vec<(String, Shape, usize, usize)>;
    let ranges_of = |trace: &Trace| trace.iter().map(|t| t.2).sum::<usize>();
    let bodies_of = |trace: &Trace| trace.iter().map(|t| t.3).sum::<usize>();
    assert!(ranges_of(on) < ranges_of(off));
    assert!(bodies_of(on) < bodies_of(off));
    eprintln!(
        "differential: ranges summed over rounds off {} on {}; body bytes summed off {} on {}",
        ranges_of(off),
        ranges_of(on),
        bodies_of(off),
        bodies_of(on)
    );
}

/// A flush rebased onto a search compaction, and a base compaction
/// installed over flushes that merged into its captured last range.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rebases_accept_merged_lists_and_answer_exactly() {
    let _serial = SERIAL.lock().await;
    init();
    set_merge_empty_ranges_override(Some(true));
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("s7-rebase");
    let mut writer = open_indexed(store.clone(), &ns, 120).await;
    let mut events = 0;
    for r in 0..4u64 {
        round(&mut writer, r, 3, &mut events).await;
    }
    // Leave a proven-empty tail and fresh deltas, so compactions are due.
    for r in 4..10u64 {
        writer
            .upsert_node("Doc", node(1, r), &doc(r, 100 + r))
            .unwrap();
        writer.flush(schema()).await.unwrap();
        writer
            .upsert_node("Event", node(2, events), &event(events))
            .unwrap();
        events += 1;
        writer.flush(schema()).await.unwrap();
    }
    check(&writer, &store, &ns, true).await;
    let expected_before = answers(&writer).await;
    assert!(writer.search_compaction_due());

    // (1) An off-lock flush proving its event empty, cut before a search
    // compaction lands: it is rebased, not redone.
    writer
        .upsert_node("Event", node(2, events), &event(events))
        .unwrap();
    events += 1;
    writer.commit_batch().await.unwrap();
    let ticket = writer.begin_background_flush().await.unwrap().unwrap();
    let compacted = writer.compact_search_segments().await.unwrap();
    assert!(compacted.source_ssts_removed > 0, "the compaction applied");
    let built = ticket.build().await.unwrap();
    let outcome = writer.install_background_flush(built).await.unwrap();
    assert!(
        matches!(outcome, BackgroundFlushInstall::Installed(_)),
        "the merged flush rebases onto the compaction"
    );
    check(&writer, &store, &ns, true).await;
    assert_eq!(answers(&writer).await, expected_before);

    // (2) A base compaction prepared after a delta and one empty flush (so
    // the captured list ends in a proven-empty range at the frontier); three
    // empty flushes land and merge into that range before it installs.
    writer.upsert_node("Doc", node(1, 7), &doc(7, 500)).unwrap();
    writer.flush(schema()).await.unwrap();
    writer
        .upsert_node("Event", node(2, events), &event(events))
        .unwrap();
    events += 1;
    writer.flush(schema()).await.unwrap();
    let captured = writer.snapshot().manifest().manifest.clone();
    let tails = |manifest: &Manifest| {
        manifest
            .search_lsm
            .iter()
            .map(|s| (s.index_name.clone(), s.proven_empty_event_ranges.clone()))
            .collect::<BTreeMap<_, _>>()
    };
    let prepared = writer
        .compaction_basis()
        .prepare_search_only(&schema())
        .await
        .unwrap();
    for _ in 0..3 {
        writer
            .upsert_node("Event", node(2, events), &event(events))
            .unwrap();
        events += 1;
        writer.flush(schema()).await.unwrap();
    }
    let before_install = writer.snapshot().manifest().manifest.clone();
    // The flushes extended the captured last range in place (a list that is
    // not an append-only extension of the captured one).
    let merged_in_place = tails(&captured).iter().any(|(name, old)| {
        let new = &tails(&before_install)[name];
        !new.starts_with(old)
    });
    assert!(merged_in_place, "the workload merges into a captured range");
    let expected = answers(&writer).await;
    let outcome = writer.install_prepared_compaction(prepared).await;
    assert!(outcome.is_ok(), "the base compaction installs: {outcome:?}");
    assert!(outcome.unwrap().source_ssts_removed > 0);
    let shape = check(&writer, &store, &ns, true).await;
    assert_eq!(answers(&writer).await, expected);
    // The three flushes' events stay proven empty after the base.
    for (_, empty, next, _, _) in &shape {
        let tail = SearchEventRange::new(next - 3, *next);
        assert!(
            empty
                .iter()
                .any(|r| r.start <= tail.start && tail.end <= r.end),
            "{empty:?} keeps {tail:?}"
        );
    }

    // Reopened (a cold reader of the committed body) it answers the same.
    drop(writer);
    let reopened = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    assert_eq!(answers(&reopened).await, expected);
    set_merge_empty_ranges_override(None);
}

/// 3.6 layout -> merged -> an older writer (merging off) appends to the
/// merged list -> merged again. Every body validates and answers exactly.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn layouts_change_in_both_directions() {
    let _serial = SERIAL.lock().await;
    init();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("s7-layouts");
    set_merge_empty_ranges_override(Some(false));
    let mut writer = open_indexed(store.clone(), &ns, 120).await;
    let mut events = 0;
    // Two rounds without a compaction, then more empty flushes: a long
    // 3.6 list.
    for r in 0..2u64 {
        round(&mut writer, r, 5, &mut events).await;
    }
    for _ in 0..6 {
        writer
            .upsert_node("Event", node(2, events), &event(events))
            .unwrap();
        events += 1;
        writer.flush(schema()).await.unwrap();
    }
    let legacy = ranges(&writer);
    assert!(legacy >= 2 * 12, "{legacy}");
    let mut previous = check(&writer, &store, &ns, false).await;
    answers(&writer).await;
    let lists = |writer: &WriterSession| {
        writer
            .snapshot()
            .manifest()
            .manifest
            .search_lsm
            .iter()
            .map(|s| (s.index_name.clone(), s.proven_empty_event_ranges.clone()))
            .collect::<BTreeMap<_, _>>()
    };

    for (step, merged) in [true, false, true].into_iter().enumerate() {
        set_merge_empty_ranges_override(Some(merged));
        drop(writer);
        writer = WriterSession::open(store.clone(), ns.clone())
            .await
            .unwrap();
        let before = lists(&writer);
        writer
            .upsert_node("Event", node(2, events), &event(events))
            .unwrap();
        events += 1;
        writer.flush(schema()).await.unwrap();
        let shape = check(&writer, &store, &ns, merged).await;
        answers(&writer).await;
        for ((name, old, old_next, ..), (_, new, next, ..)) in previous.iter().zip(&shape) {
            // The same events as before, plus the flush's own event.
            let mut expected = old.clone();
            expected.push(SearchEventRange::new(*old_next, *next));
            assert_eq!(*new, event_set(&expected), "step {step} {name}");
        }
        let after = lists(&writer);
        for (name, old) in &before {
            if merged {
                assert!(after[name].len() <= old.len() + 1, "step {step} {name}");
            } else {
                // A 3.6 writer only appends, to whatever layout it found.
                assert!(after[name].starts_with(old), "step {step} {name}");
                assert_eq!(after[name].len(), old.len() + 1, "step {step} {name}");
            }
        }
        if merged {
            assert!(ranges(&writer) < legacy, "step {step}: merged");
        }
        round(&mut writer, 10 + step as u64, 2, &mut events).await;
        previous = check(&writer, &store, &ns, merged).await;
        answers(&writer).await;
    }
    set_merge_empty_ranges_override(None);
}

/// The bloat shape: indexes with no delta segment and hundreds of flushes
/// that leave them unchanged, plus long text properties. The body written
/// with both reductions is compared with the 3.6 body and with the size the
/// offline estimate predicts from the 3.6 body.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_bloat_shape_shrinks_as_predicted() {
    let _serial = SERIAL.lock().await;
    init();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let flushes = 400u64;
    let mut sizes = Vec::new();
    for slim in [false, true] {
        set_merge_empty_ranges_override(Some(slim));
        set_stat_string_cap_override(Some(if slim { 64 } else { 0 }));
        let ns = paths(if slim { "s7-bloat-on" } else { "s7-bloat-off" });
        let mut writer = open_indexed(store.clone(), &ns, 60).await;
        for n in 0..flushes {
            writer.upsert_node("Event", node(2, n), &event(n)).unwrap();
            writer.flush(schema()).await.unwrap();
            if n % 50 == 49 {
                writer.compact_l0(&schema()).await.unwrap();
            }
        }
        // Measured as a namespace at rest: its last compaction folded the
        // flushed rows, so the body is mostly the search states.
        writer.compact_l0(&schema()).await.unwrap();
        check(&writer, &store, &ns, slim).await;
        answers(&writer).await;
        let manifest: Manifest = (*writer.snapshot().manifest().manifest).clone();
        sizes.push((manifest, body_len(&writer), ranges(&writer)));
    }
    set_merge_empty_ranges_override(None);
    set_stat_string_cap_override(None);
    let (legacy, off, off_ranges) = &sizes[0];
    let (_, on, on_ranges) = &sizes[1];
    assert!(*off_ranges >= 2 * flushes as usize, "{off_ranges}");
    assert!(*on_ranges <= 4, "at most two ranges per index: {on_ranges}");

    // The offline estimate: the 3.6 body with its ranges merged and its
    // string bounds cut, nothing else changed.
    let mut predicted = legacy.clone();
    for state in &mut predicted.search_lsm {
        merge_adjacent_ranges(&mut state.proven_empty_event_ranges);
    }
    for sst in &mut predicted.ssts {
        for stat in &mut sst.per_label_property_stats {
            stat.min = stat
                .min
                .take()
                .map(|v| namidb_storage::manifest_slim::cap_stat_min(v, Some(64)));
            stat.max = stat
                .max
                .take()
                .map(|v| namidb_storage::manifest_slim::cap_stat_max(v, Some(64)));
        }
    }
    let predicted = serde_json::to_vec(&predicted).unwrap().len();
    let ratio = *on as f64 / *off as f64;
    let predicted_ratio = predicted as f64 / *off as f64;
    eprintln!(
        "bloat shape: 3.6 body {off} B ({off_ranges} ranges), 3.7 body {on} B ({on_ranges} \
         ranges), ratio {ratio:.3}, predicted {predicted} B ratio {predicted_ratio:.3}"
    );
    assert!(ratio < 0.9, "ratio {ratio}");
    assert!(
        (ratio - predicted_ratio).abs() < 0.01,
        "measured {ratio:.3} vs predicted {predicted_ratio:.3}"
    );
}

// ─── request counting ────────────────────────────────────────────────────

#[derive(Clone, Debug)]
struct Request {
    op: &'static str,
    path: String,
    bytes: u64,
    start: u64,
    end: u64,
}

/// Records requests while `recording`, each after a fixed latency.
#[derive(Debug)]
struct RecordingStore {
    inner: InMemory,
    recording: AtomicBool,
    latency_ms: AtomicU64,
    log: Mutex<Vec<Request>>,
    clock: AtomicU64,
}

impl RecordingStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: InMemory::new(),
            recording: AtomicBool::new(false),
            latency_ms: AtomicU64::new(0),
            log: Mutex::new(Vec::new()),
            clock: AtomicU64::new(0),
        })
    }

    fn start(&self, latency_ms: u64) {
        self.log.lock().unwrap().clear();
        self.latency_ms.store(latency_ms, Ordering::SeqCst);
        self.recording.store(true, Ordering::SeqCst);
    }

    fn stop(&self) -> Vec<Request> {
        self.recording.store(false, Ordering::SeqCst);
        self.latency_ms.store(0, Ordering::SeqCst);
        std::mem::take(&mut *self.log.lock().unwrap())
    }

    async fn around<T>(
        &self,
        op: &'static str,
        path: &Path,
        bytes: u64,
        call: impl std::future::Future<Output = T>,
    ) -> T {
        let start = self.clock.fetch_add(1, Ordering::SeqCst);
        let latency = self.latency_ms.load(Ordering::SeqCst);
        if latency > 0 {
            tokio::time::sleep(Duration::from_millis(latency)).await;
        }
        let out = call.await;
        let end = self.clock.fetch_add(1, Ordering::SeqCst);
        if self.recording.load(Ordering::SeqCst) {
            self.log.lock().unwrap().push(Request {
                op,
                path: path.as_ref().to_string(),
                bytes,
                start,
                end,
            });
        }
        out
    }
}

impl fmt::Display for RecordingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RecordingStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for RecordingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let bytes = payload.content_length() as u64;
        self.around(
            "PUT",
            location,
            bytes,
            self.inner.put_opts(location, payload, opts),
        )
        .await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.around(
            "MPU",
            location,
            0,
            self.inner.put_multipart_opts(location, opts),
        )
        .await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let op = if options.head { "HEAD" } else { "GET" };
        self.around(op, location, 0, self.inner.get_opts(location, options))
            .await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        if self.recording.load(Ordering::SeqCst) {
            self.log.lock().unwrap().push(Request {
                op: "DELETE",
                path: String::new(),
                bytes: 0,
                start: 0,
                end: 0,
            });
        }
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if self.recording.load(Ordering::SeqCst) {
            self.log.lock().unwrap().push(Request {
                op: "LIST",
                path: prefix.map(|p| p.to_string()).unwrap_or_default(),
                bytes: 0,
                start: 0,
                end: 0,
            });
        }
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        let path = prefix.cloned().unwrap_or_default();
        self.around("LIST", &path, 0, self.inner.list_with_delimiter(prefix))
            .await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.around("COPY", to, 0, self.inner.copy_opts(from, to, options))
            .await
    }
}

/// Number of dependent rounds: the longest chain of requests each starting
/// after the previous one ended.
fn rounds(log: &[Request]) -> usize {
    let mut sorted = log.to_vec();
    sorted.sort_by_key(|r| r.start);
    let mut depth = vec![1usize; sorted.len()];
    for i in 0..sorted.len() {
        for j in 0..i {
            if sorted[i].start > sorted[j].end {
                depth[i] = depth[i].max(depth[j] + 1);
            }
        }
    }
    depth.into_iter().max().unwrap_or(0)
}

/// Requests per kind, with every UUID-named object collapsed to its kind.
fn profile(log: &[Request]) -> BTreeMap<String, usize> {
    let mut out = BTreeMap::new();
    for r in log {
        let tail = r.path.rsplit('/').next().unwrap_or("");
        let kind = if r.path.contains("/manifest/pointer/") {
            "pointer".to_string()
        } else if r.path.contains("/manifest/v") {
            "body".to_string()
        } else if r.path.ends_with("current.json") {
            "current".to_string()
        } else if r.path.contains("/wal/") {
            "wal".to_string()
        } else {
            tail.split_once('.')
                .map(|(_, ext)| ext.to_string())
                .unwrap_or_else(|| tail.split('-').next_back().unwrap_or("").to_string())
        };
        *out.entry(format!("{} {kind}", r.op)).or_insert(0) += 1;
    }
    out
}

/// Commits and flushes make the same requests, in the same number of
/// dependent rounds, with merging and the string cap on as off; at 30 ms per
/// request they take the same time, and the body PUT is smaller.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn commits_and_flushes_gain_no_request_and_no_round() {
    let _serial = SERIAL.lock().await;
    init();
    let mut results = Vec::new();
    for slim in [false, true] {
        set_merge_empty_ranges_override(Some(slim));
        set_stat_string_cap_override(Some(if slim { 64 } else { 0 }));
        let store = RecordingStore::new();
        let ns = paths(if slim { "s7-req-on" } else { "s7-req-off" });
        let mut writer = open_indexed(store.clone(), &ns, 60).await;
        for n in 0..40u64 {
            writer.upsert_node("Event", node(2, n), &event(n)).unwrap();
            writer.flush(schema()).await.unwrap();
        }
        let mut measured = Vec::new();
        for (i, latency) in [0u64, 30, 30].into_iter().enumerate() {
            // A plain commit.
            writer
                .upsert_node("Event", node(2, 100 + i as u64), &event(100 + i as u64))
                .unwrap();
            store.start(latency);
            let t = Instant::now();
            writer.commit_batch().await.unwrap();
            let commit_time = t.elapsed();
            let commit = store.stop();
            // An empty flush (one merged range per index on the slim side).
            writer
                .upsert_node("Event", node(2, 200 + i as u64), &event(200 + i as u64))
                .unwrap();
            store.start(latency);
            let t = Instant::now();
            writer.flush(schema()).await.unwrap();
            let flush_time = t.elapsed();
            let flush = store.stop();
            measured.push((commit, commit_time, flush, flush_time));
        }
        results.push(measured);
    }
    set_merge_empty_ranges_override(None);
    set_stat_string_cap_override(None);
    for (i, (off, on)) in results[0].iter().zip(&results[1]).enumerate() {
        let body = |log: &[Request]| {
            log.iter()
                .filter(|r| r.op == "PUT" && r.path.contains("/manifest/v"))
                .map(|r| r.bytes)
                .sum::<u64>()
        };
        for (what, a, b) in [("commit", &off.0, &on.0), ("flush", &off.2, &on.2)] {
            assert_eq!(profile(a), profile(b), "{what} {i}: request kinds differ");
            assert_eq!(a.len(), b.len(), "{what} {i}: request count differs");
            assert_eq!(rounds(a), rounds(b), "{what} {i}: dependent rounds differ");
            assert!(body(b) <= body(a), "{what} {i}: body grew");
        }
        eprintln!(
            "pass {i}: commit {} req/{} rounds off {:?} on {:?}; flush {} req/{} rounds off \
             {:?} on {:?}; flush body off {} B on {} B",
            on.0.len(),
            rounds(&on.0),
            off.1,
            on.1,
            on.2.len(),
            rounds(&on.2),
            off.3,
            on.3,
            body(&off.2),
            body(&on.2)
        );
        if i > 0 {
            // 30 ms per request: the same rounds take the same time, within
            // scheduling noise.
            let slack = Duration::from_millis(60);
            assert!(
                on.1 <= off.1 + slack,
                "commit {i}: {:?} vs {:?}",
                on.1,
                off.1
            );
            assert!(
                on.3 <= off.3 + slack,
                "flush {i}: {:?} vs {:?}",
                on.3,
                off.3
            );
        }
    }
}

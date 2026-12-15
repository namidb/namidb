//! 3.8 W3: the full-text base scan decides membership from the raw labels
//! before decoding a row, decodes members without re-encoding them,
//! tokenizes each member once and fetches the Nodes bodies concurrently.
//! Its artifact must equal the 3.7 scan's byte for byte.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::Value;
use object_store::memory::InMemory;
use object_store::ObjectStore;

use super::*;
use crate::manifest::TextIndexDescriptor;
use crate::test_support::SEARCH_COMPACTION_ENV;
use crate::{NodeWriteRecord, WriterSession};

static REFERENCE: AtomicBool = AtomicBool::new(false);
static FIXED_SST_ID: Mutex<Option<Uuid>> = Mutex::new(None);

/// Whether the base scan runs the 3.7 code path.
pub(super) fn reference_scan() -> bool {
    REFERENCE.load(Ordering::SeqCst)
}

/// The output id a base build without checkpoints uses, when fixed.
pub(super) fn fixed_sst_id() -> Option<Uuid> {
    *FIXED_SST_ID
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

const INDEX: &str = "doc_ft";
const LABEL: &str = "Doc";
const OTHER: &str = "Other";
const WORDS: &[&str] = &[
    "alpha", "bravo", "Charlie", "délta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa", "québec", "romeo", "東京", "über",
];

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                PropertyDef::new("title", DataType::Utf8, true).unwrap(),
                PropertyDef::new("blob", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .label(LabelDef {
            name: OTHER.into(),
            properties: vec![
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                PropertyDef::new("blob", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

fn id(ordinal: u64) -> NodeId {
    let mut bytes = [0u8; 16];
    bytes[0] = 0x6b;
    bytes[8..].copy_from_slice(&ordinal.to_be_bytes());
    NodeId::from_uuid(uuid::Uuid::from_bytes(bytes))
}

fn words(ordinal: u64, version: u64, count: u64) -> String {
    (0..count)
        .map(|slot| WORDS[((ordinal * 7 + slot * 5 + version * 3) % WORDS.len() as u64) as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

fn record(ordinal: u64, version: u64, body: bool, title: bool) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    if body {
        properties.insert(
            "body".into(),
            Value::Str(format!(
                "{} n{ordinal}",
                words(ordinal, version, 3 + ordinal % 9)
            )),
        );
    }
    if title {
        properties.insert("title".into(), Value::Str(words(ordinal + 1, version, 2)));
    }
    // A large non-indexed property, so non-members are expensive to decode.
    properties.insert("blob".into(), Value::Str(format!("{:0>400}", ordinal)));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

/// Seed (Docs and Others), then the index, then churn across flushes:
/// updates, deletes, re-inserts, relabels both ways, a Doc without text.
async fn corpus(name: &str) -> (WriterSession, Arc<dyn ObjectStore>, NamespacePaths) {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();
    for ordinal in 0..900 {
        let label = if ordinal % 3 == 0 { OTHER } else { LABEL };
        writer
            .upsert_node(
                label,
                id(ordinal),
                &record(ordinal, 0, true, label == LABEL),
            )
            .unwrap();
    }
    writer.flush(schema()).await.unwrap();
    for ordinal in (0..900).step_by(5) {
        writer
            .upsert_node(LABEL, id(ordinal), &record(ordinal, 1, true, true))
            .unwrap();
    }
    for ordinal in (1..900).step_by(11) {
        writer.tombstone_node(LABEL, id(ordinal)).unwrap();
    }
    writer.flush(schema()).await.unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new(
                INDEX.into(),
                LABEL.into(),
                vec!["body".into(), "title".into()],
            ),
            false,
        )
        .await
        .unwrap();
    for ordinal in (2..900).step_by(13) {
        writer
            .upsert_node(OTHER, id(ordinal), &record(ordinal, 2, true, false))
            .unwrap();
    }
    for ordinal in (3..900).step_by(17) {
        writer
            .upsert_node(LABEL, id(ordinal), &record(ordinal, 3, false, false))
            .unwrap();
    }
    for ordinal in (1..900).step_by(22) {
        writer
            .upsert_node(LABEL, id(ordinal), &record(ordinal, 4, true, true))
            .unwrap();
    }
    for ordinal in 900..960 {
        writer
            .upsert_node(LABEL, id(ordinal), &record(ordinal, 0, true, true))
            .unwrap();
    }
    writer.flush(schema()).await.unwrap();
    (writer, store, paths)
}

fn text_base_selections(manifest: &Manifest) -> Vec<SearchCompactionSelection> {
    let policy = SearchCompactionPolicy {
        delta_trigger_segments: 4,
        hard_segment_cap: 24,
        base_compact_bytes: u64::MAX,
        base_stale_percent: u64::MAX,
        force_base: true,
        vector_base_delta_rows: u64::MAX,
        vector_base_max_input_bytes: u64::MAX,
        vector_base_growth_percent: 0,
        vector_base_max_delta_rows: Some(u64::MAX),
        write_pressure: false,
    };
    select_search_compactions(manifest, policy)
        .unwrap()
        .into_iter()
        .filter(|selection| {
            selection.captured_state.kind == SearchLsmKind::Text
                && selection.mode == SearchCompactionMode::BasePrefix
        })
        .collect()
}

async fn scan_base(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    loaded: &LoadedManifest,
    reference: bool,
    fetch_concurrency: &str,
) -> (PreparedSearchCompaction, Bytes) {
    REFERENCE.store(reference, Ordering::SeqCst);
    std::env::set_var(SEARCH_BASE_FETCH_CONCURRENCY_ENV, fetch_concurrency);
    let selections = text_base_selections(&loaded.manifest);
    assert_eq!(selections.len(), 1, "one text base to build");
    let prepared = prepare_search_compactions_with(
        store.clone(),
        paths,
        loaded,
        selections,
        false,
        false,
        false,
        None,
    )
    .await
    .unwrap()
    .0;
    REFERENCE.store(false, Ordering::SeqCst);
    std::env::remove_var(SEARCH_BASE_FETCH_CONCURRENCY_ENV);
    let [prepared] = <[_; 1]>::try_from(prepared).unwrap_or_else(|_| panic!("one base"));
    let output = prepared.output.as_ref().expect("a non-empty base");
    let body = super::super::get_sst_body(store.as_ref(), paths, &output.descriptor)
        .await
        .unwrap();
    // The next scan writes the same (fixed) output path, create-only.
    if let Some(descriptor) = prepared.output_descriptor() {
        let path = object_store::path::Path::from(format!(
            "{}/{}",
            paths.namespace_prefix().as_ref(),
            descriptor.path
        ));
        store.delete(&path).await.unwrap();
    }
    (prepared, body)
}

#[allow(clippy::await_holding_lock)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_label_first_scan_writes_the_37_base_byte_for_byte() {
    let _env = SEARCH_COMPACTION_ENV
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (writer, store, paths) = corpus("w3-text-scan-parity").await;
    let loaded = writer.snapshot().manifest().clone();
    let nodes = loaded
        .manifest
        .ssts
        .iter()
        .filter(|descriptor| descriptor.kind == SstKind::Nodes)
        .count();
    assert!(nodes >= 3, "several Nodes SSTs to merge: {nodes}");
    *FIXED_SST_ID.lock().unwrap() = Some(Uuid::now_v7());

    let (reference, reference_body) = scan_base(&store, &paths, &loaded, true, "1").await;
    for concurrency in ["1", "8"] {
        let (current, current_body) = scan_base(&store, &paths, &loaded, false, concurrency).await;
        assert!(
            current_body == reference_body,
            "fetch concurrency {concurrency}: the 3.8 scan must write the 3.7 base byte for byte"
        );
        let (reference_output, current_output) = (
            reference.output.as_ref().unwrap(),
            current.output.as_ref().unwrap(),
        );
        assert_eq!(reference_output.segment, current_output.segment);
        assert_eq!(
            reference_output.descriptor.kind_specific,
            current_output.descriptor.kind_specific
        );
        assert_eq!(
            reference_output.descriptor.row_count,
            current_output.descriptor.row_count
        );
        assert_eq!(reference.metrics.live_rows, current.metrics.live_rows);
    }
    *FIXED_SST_ID.lock().unwrap() = None;
    // Members: Docs that are live and carry text.
    assert!(
        reference.metrics.live_rows > 400,
        "{}",
        reference.metrics.live_rows
    );
}

#[test]
fn membership_on_raw_labels_matches_the_decoded_test() {
    let record = |labels: Vec<u32>| NodeWriteRecord {
        labels,
        ..Default::default()
    };
    for (labels, scope) in [
        (vec![], "Doc"),
        (vec![], "Other"),
        (vec![], ""),
        (vec![1], ""),
        (vec![2], "Doc"),
        (vec![1, 2], "Other"),
    ] {
        for label_id in [None, Some(1), Some(3)] {
            assert_eq!(
                carries_label(label_id, "Doc", &record(labels.clone()), scope),
                carries_label_ids(label_id, "Doc", &labels, scope),
                "{labels:?} {scope} {label_id:?}"
            );
        }
    }
}

fn nodes_descriptor(scope: &str, rows: u64, bytes: u64) -> SstDescriptor {
    let id = Uuid::now_v7();
    SstDescriptor {
        id,
        kind: SstKind::Nodes,
        scope: scope.into(),
        level: SstLevel::L0,
        path: format!("sst/level0/{id}.body"),
        size_bytes: bytes,
        row_count: rows,
        created_at: Utc::now(),
        min_key: [0; 16],
        max_key: [0xff; 16],
        min_lsn: 1,
        max_lsn: 1,
        schema_version_min: 0,
        schema_version_max: 0,
        property_stats: Vec::new(),
        kind_specific: KindSpecificStats::Nodes { tombstone_count: 0 },
        bloom: None,
        unique_property_indices: Vec::new(),
        equality_property_indices: Vec::new(),
        composite_equality_indices: Vec::new(),
        label_index: None,
        node_locator: None,
        per_label_property_stats: Vec::new(),
        property_keys: None,
    }
}

#[test]
fn the_member_estimate_counts_the_label_share_of_each_nodes_sst() {
    use crate::manifest::{LabelIndexDescriptor, PropertyIndexFormat};
    let mut manifest = Manifest::empty(crate::fence::Epoch::ZERO, Uuid::now_v7());
    manifest.text_indexes.push(TextIndexDescriptor::new(
        INDEX.into(),
        LABEL.into(),
        vec!["body".into()],
    ));
    let doc = manifest.label_dict.intern(LABEL).get();
    let other = manifest.label_dict.intern(OTHER).get();
    // A mixed SST: a quarter of its rows are Docs.
    let mut mixed = nodes_descriptor("", 1_000, 4_000);
    mixed.label_index = Some(LabelIndexDescriptor {
        path: String::new(),
        size_bytes: 0,
        label_count: 2,
        posting_count: 1_000,
        format: PropertyIndexFormat::default(),
        per_label_counts: vec![(doc, 250), (other, 750)],
    });
    manifest.ssts.push(mixed);
    // Another label's SST, and one of the index's own label.
    manifest.ssts.push(nodes_descriptor(OTHER, 100, 10_000));
    manifest.ssts.push(nodes_descriptor(LABEL, 100, 700));
    // A legacy SST without counts counts in full.
    manifest.ssts.push(nodes_descriptor("", 10, 300));
    let selection = SearchCompactionSelection {
        mode: SearchCompactionMode::BasePrefix,
        captured_state: SearchLsmState {
            index_name: INDEX.into(),
            kind: SearchLsmKind::Text,
            ..Default::default()
        },
        selected_segment_start: 0,
        selected_descriptors: Vec::new(),
        selected_event_ranges: Vec::new(),
        captured_coverage_digest: 0,
        hard_segment_cap: 24,
    };
    assert_eq!(
        estimated_member_bytes(&manifest, &selection),
        1_000 + 700 + 300
    );
}

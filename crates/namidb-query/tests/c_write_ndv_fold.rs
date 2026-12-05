//! 3.6 c-write (stress-5): after many level-0 flushes the manifest carries
//! one real NDV sketch per `(label, property)` among the level-0 node SSTs,
//! the body a commit rewrites shrinks accordingly, and the planner's NDV is
//! the same union of every value it was before.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_core::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_query::cost::StatsCatalog;
use namidb_storage::sst::hll::Hll;
use namidb_storage::{NamespacePaths, NodeWriteRecord, SstKind, SstLevel, WriterSession};
use object_store::memory::InMemory;

#[tokio::test]
async fn level0_sketches_fold_into_one_holder_with_the_same_ndv() {
    if !namidb_storage::ndv_fold::fold_enabled() {
        return;
    }
    let paths = NamespacePaths::new("tenants", NamespaceId::new("c-write-ndv").unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Item".into(),
            properties: vec![
                PropertyDef::new("a", DataType::Int64, true).unwrap(),
                PropertyDef::new("b", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build();
    let rounds = 8i64;
    let per_round = 100i64;
    let folded_before = namidb_storage::ndv_fold::folded_sketches();
    for round in 0..rounds {
        for i in 0..per_round {
            let n = round * per_round + i;
            writer
                .upsert_node(
                    "Item",
                    NodeId::new(),
                    &NodeWriteRecord {
                        properties: BTreeMap::from([
                            ("a".into(), Value::I64(n)),
                            ("b".into(), Value::Str(format!("v{}", n % 50))),
                        ]),
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema.clone()).await.unwrap();
    }
    let snapshot = writer.snapshot();
    let manifest = &snapshot.manifest().manifest;
    let l0: Vec<_> = manifest
        .ssts
        .iter()
        .filter(|d| d.kind == SstKind::Nodes && d.level == SstLevel::L0)
        .collect();
    if l0.len() < 2 {
        // A compaction merged the level-0 SSTs: nothing left to fold.
        return;
    }
    // One real sketch per property among the level-0 descriptors.
    for property in ["a", "b"] {
        let real = l0
            .iter()
            .flat_map(|d| d.per_label_property_stats.iter())
            .filter(|s| s.property == property)
            .filter(|s| {
                s.ndv_estimate
                    .as_ref()
                    .is_some_and(|bytes| Hll::from_bytes(bytes.as_bytes()).is_ok())
            })
            .count();
        assert_eq!(real, 1, "{property}: one level-0 holder");
    }
    assert!(namidb_storage::ndv_fold::folded_sketches() > folded_before);
    // The planner sees every value: NDV of `a` ~ 800, of `b` = 50 (HLL error).
    let catalog = StatsCatalog::from_manifest(manifest);
    let item = catalog.label("Item").unwrap();
    let a = item.properties["a"].ndv.expect("a ndv");
    let b = item.properties["b"].ndv.expect("b ndv");
    let total = (rounds * per_round) as u64;
    assert!(
        a * 10 >= total * 9 && a * 10 <= total * 11,
        "a ndv {a} vs {total}"
    );
    assert!((45..=55).contains(&b), "b ndv {b}");
    // Each body carries at most one ~1 KiB sketch per property for level 0.
    let body = serde_json::to_vec(&**manifest).unwrap().len();
    assert!(
        body < l0.len() * 2_500 + 2 * 4_000,
        "manifest body {body} bytes for {} level-0 SSTs",
        l0.len()
    );
}

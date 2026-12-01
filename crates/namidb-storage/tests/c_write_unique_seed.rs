//! 3.6 c-write (stress-4 / FMW-6): unique checks on integer and float keys
//! are answered by point seeds from the equality sidecars and the memtable,
//! never by a label scan, with the exact answers of the strict unique-key
//! semantics (an integer and a float are distinct keys) and with staged
//! rows overlaid.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::value::Value;
use namidb_storage::{NamespacePaths, NodeWriteRecord, UniqueProbe, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(property: &str, value: Value) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([(property.to_string(), value)]),
        schema_version: 1,
        ..Default::default()
    }
}

fn schema() -> namidb_core::Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Acct".into(),
            properties: vec![PropertyDef::new("code", DataType::Int64, false)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .label(LabelDef {
            name: "Pt".into(),
            properties: vec![PropertyDef::new("x", DataType::Float64, false)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .build()
}

/// The strict answer from a scan: the holder of exactly `value`.
async fn expected(
    writer: &WriterSession,
    label: &str,
    property: &str,
    value: &Value,
) -> UniqueProbe {
    let rows = writer.overlay_snapshot().scan_label(label).await.unwrap();
    let holders: Vec<NodeId> = rows
        .iter()
        .filter(|row| {
            row.properties.get(property).is_some_and(|stored| {
                std::mem::discriminant(stored) == std::mem::discriminant(value)
                    && match (stored, value) {
                        (Value::F64(a), Value::F64(b)) => a == b,
                        _ => stored == value,
                    }
            })
        })
        .map(|row| row.id)
        .collect();
    match holders.as_slice() {
        [] => UniqueProbe::NoConflict,
        [one] => UniqueProbe::Conflict(*one),
        _ => panic!("duplicate holders"),
    }
}

#[tokio::test]
async fn integer_and_float_unique_keys_are_point_seeded_with_exact_answers() {
    if !namidb_storage::unique_point_seed_any_type_enabled()
        || !namidb_storage::unique_point_seed_enabled()
    {
        return;
    }
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("c-write-seed").unwrap());
    let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    let mut ids = BTreeMap::new();
    for code in 0..50i64 {
        let id = NodeId::new();
        writer
            .upsert_node("Acct", id, &record("code", Value::I64(code)))
            .unwrap();
        ids.insert(code, id);
    }
    for x in [1.5f64, 2.0, -3.0] {
        writer
            .upsert_node("Pt", NodeId::new(), &record("x", Value::F64(x)))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    // Committed but not flushed: answered from the memtable claimants.
    let late = NodeId::new();
    writer
        .upsert_node("Acct", late, &record("code", Value::I64(700)))
        .unwrap();
    writer.commit_batch().await.unwrap();
    drop(writer);
    namidb_storage::prune_shared_caches(&paths);

    // A fresh session: the unique index knows nothing yet.
    let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    let (seeded_before, _) = namidb_storage::unique_point_seed_any_type_stats();
    for (label, property, value) in [
        ("Acct", "code", Value::I64(7)),
        ("Acct", "code", Value::I64(999)),
        ("Acct", "code", Value::F64(7.0)),
        ("Acct", "code", Value::I64(700)),
        ("Pt", "x", Value::F64(2.0)),
        ("Pt", "x", Value::I64(2)),
        ("Pt", "x", Value::F64(1.5)),
    ] {
        let got = writer
            .unique_probe(label, &[(property, &value)], None)
            .await
            .unwrap();
        assert_eq!(
            got,
            expected(&writer, label, property, &value).await,
            "{label}.{property} = {value:?}"
        );
    }
    assert_eq!(
        writer
            .unique_probe("Acct", &[("code", &Value::I64(7))], None)
            .await
            .unwrap(),
        UniqueProbe::Conflict(ids[&7])
    );
    assert_eq!(
        writer
            .unique_probe("Acct", &[("code", &Value::I64(700))], None)
            .await
            .unwrap(),
        UniqueProbe::Conflict(late)
    );

    // Staged rows overlay the committed answer.
    let staged = NodeId::new();
    writer
        .upsert_node("Acct", staged, &record("code", Value::I64(500)))
        .unwrap();
    writer.tombstone_node("Acct", ids[&8]).unwrap();
    writer
        .upsert_node("Acct", ids[&9], &record("code", Value::I64(901)))
        .unwrap();
    for (value, answer) in [
        (Value::I64(500), UniqueProbe::Conflict(staged)),
        (Value::I64(8), UniqueProbe::NoConflict),
        (Value::I64(9), UniqueProbe::NoConflict),
        (Value::I64(901), UniqueProbe::Conflict(ids[&9])),
    ] {
        assert_eq!(
            writer
                .unique_probe("Acct", &[("code", &value)], None)
                .await
                .unwrap(),
            answer,
            "{value:?}"
        );
    }
    assert_eq!(
        writer.unique_index().populate_scans(),
        0,
        "no unique check scanned the label"
    );
    assert!(namidb_storage::unique_point_seed_any_type_stats().0 > seeded_before);
    writer.discard_batch();

    // Batch priming, then a differential against the scan for every key.
    let tuples: Vec<Vec<Value>> = (0..80i64).map(|code| vec![Value::I64(code)]).collect();
    let names = vec!["code".to_string()];
    writer
        .prime_unique_keys("Acct", &names, &tuples)
        .await
        .unwrap();
    for code in 0..80i64 {
        let value = Value::I64(code);
        assert_eq!(
            writer
                .unique_probe("Acct", &[("code", &value)], None)
                .await
                .unwrap(),
            expected(&writer, "Acct", "code", &value).await,
            "code {code}"
        );
    }
    assert_eq!(writer.unique_index().populate_scans(), 0);
}

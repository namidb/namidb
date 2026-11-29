//! A correlated lookup by another node's numeric property (`MATCH (p:P)
//! MATCH (i:I) WHERE i.num = p.nref`) resolves its values through the
//! equality index in batches instead of one probe per bound row, with the
//! rows of the scan of an unindexed twin property.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};

fn record(props: Vec<(&str, CoreValue)>) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: props
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<BTreeMap<_, _>>(),
        schema_version: 1,
        ..Default::default()
    }
}

async fn corpus() -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new("corr-num").unwrap());
    let mut w = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    // Identifiers 0..300 (num and its unindexed twin unum); 0..30 twice.
    for n in 0..300i64 {
        let copies = if n < 30 { 2 } else { 1 };
        for c in 0..copies {
            w.upsert_node(
                "I",
                NodeId::new(),
                &record(vec![
                    ("num", CoreValue::I64(n)),
                    ("unum", CoreValue::I64(n)),
                    ("tag", CoreValue::Str(format!("i{n}-{c}"))),
                ]),
            )
            .unwrap();
        }
    }
    // People: integer refs (some missing), integral and fractional floats,
    // a string that must not match, a null.
    let mut refs: Vec<CoreValue> = (0..400).step_by(3).map(CoreValue::I64).collect();
    refs.push(CoreValue::F64(12.0));
    refs.push(CoreValue::F64(12.5));
    refs.push(CoreValue::Str("12".into()));
    refs.push(CoreValue::Null);
    for (k, nref) in refs.into_iter().enumerate() {
        let mut props = vec![("kind", CoreValue::Str("k1".into()))];
        props.push(("pid", CoreValue::I64(k as i64)));
        if !matches!(nref, CoreValue::Null) {
            props.push(("nref", nref));
        }
        w.upsert_node("P", NodeId::new(), &record(props)).unwrap();
    }
    w.commit_batch().await.unwrap();
    w.create_property_index("I", "num").await.unwrap();
    w
}

async fn rows(w: &WriterSession, query: &str) -> Vec<String> {
    let snapshot = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    let out = execute(&plan, &snapshot, &Params::new()).await.unwrap();
    let mut out: Vec<String> = out
        .iter()
        .map(|row| match (row.get("pid"), row.get("tag")) {
            (Some(RuntimeValue::Integer(p)), Some(RuntimeValue::String(t))) => format!("{p}:{t}"),
            other => panic!("{other:?}"),
        })
        .collect();
    out.sort();
    out
}

#[tokio::test]
async fn numeric_correlated_lookup_is_batched_and_exact() {
    let w = corpus().await;
    let before = namidb_query::exec::plan_routes::counters().correlated_batched;
    let indexed = rows(
        &w,
        "MATCH (p:P) WHERE p.kind = 'k1' MATCH (i:I) WHERE i.num = p.nref \
         RETURN p.pid AS pid, i.tag AS tag",
    )
    .await;
    let after = namidb_query::exec::plan_routes::counters().correlated_batched;
    let scanned = rows(
        &w,
        "MATCH (p:P) WHERE p.kind = 'k1' MATCH (i:I) WHERE i.unum = p.nref \
         RETURN p.pid AS pid, i.tag AS tag",
    )
    .await;
    // `12.0 = 12` in Cypher: the index route (batched or per row) finds
    // the integer rows for the integral float; the hash join over the
    // unindexed twin keys them apart (as in 3.5.5), so compare without it.
    let float_ref: Vec<String> = indexed
        .iter()
        .filter(|row| row.starts_with("134:"))
        .cloned()
        .collect();
    assert_eq!(
        float_ref,
        vec!["134:i12-0".to_string(), "134:i12-1".to_string()]
    );
    let without: Vec<String> = indexed
        .iter()
        .filter(|row| !row.starts_with("134:"))
        .cloned()
        .collect();
    assert_eq!(without, scanned);
    // 0..300 step 3 -> 100 refs, of which 10 are below 30 (two rows each),
    // plus the integral float 12.0 (two rows).
    assert_eq!(indexed.len(), 100 + 10 + 2);
    assert!(after > before, "the batched route answered");
}

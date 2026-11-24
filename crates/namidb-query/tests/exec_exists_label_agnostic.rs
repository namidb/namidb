//! `[NOT] EXISTS` over an unlabelled, index-anchored outer node.
//!
//! `MATCH (n {k: $v})` with `k` indexed on some label plans as a
//! label-agnostic `NodeByPropertyValue` whose label is the internal empty
//! sentinel. The decorrelation rewrite used to read that sentinel as a real
//! label and build the EXISTS inner side over a scan of label "", which
//! matches nothing: EXISTS was always false and NOT EXISTS always true. The
//! optimized plan must agree with the lowered (unrewritten) plan, and with
//! the spelling that names the label, in both polarities.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{execute, explain, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn schema() -> Schema {
    let mut k = PropertyDef::new("k", DataType::Utf8, true).unwrap();
    k.indexed = true;
    SchemaBuilder::new()
        .label(LabelDef {
            name: "A".into(),
            properties: vec![k, PropertyDef::new("n", DataType::Int64, true).unwrap()],
        })
        .unwrap()
        .label(LabelDef {
            name: "B".into(),
            properties: vec![PropertyDef::new("n", DataType::Int64, true).unwrap()],
        })
        .unwrap()
        .build()
}

fn rec(props: &[(&str, CoreValue)]) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: props
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect::<BTreeMap<_, _>>(),
        schema_version: 0,
        ..Default::default()
    }
}

/// `A{k:'x'}` and `A{k:'z'}` have an `R` edge to a `B`; `A{k:'y'}` has
/// none. Flushed so the catalog sees the index, plus one memtable node.
async fn fixture() -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("exists-agnostic").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let b = NodeId::new();
    w.upsert_node("B", b, &rec(&[("n", CoreValue::I64(0))]))
        .unwrap();
    for (i, k) in ["x", "y", "z"].iter().enumerate() {
        let a = NodeId::new();
        w.upsert_node(
            "A",
            a,
            &rec(&[
                ("k", CoreValue::Str((*k).into())),
                ("n", CoreValue::I64(i as i64)),
            ]),
        )
        .unwrap();
        if *k != "y" {
            w.upsert_edge("R", a, b, &EdgeWriteRecord::default())
                .unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    w.flush(schema()).await.unwrap();
    // Memtable: another `A{k:'w'}` with an edge.
    let a = NodeId::new();
    w.upsert_node(
        "A",
        a,
        &rec(&[("k", CoreValue::Str("w".into())), ("n", CoreValue::I64(9))]),
    )
    .unwrap();
    w.upsert_edge("R", a, b, &EdgeWriteRecord::default())
        .unwrap();
    w.commit_batch().await.unwrap();
    w
}

async fn ks(w: &WriterSession, q: &str, v: &str, optimized: bool) -> Vec<String> {
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let lowered = lower(&parse(q).unwrap()).unwrap();
    let plan = if optimized {
        optimize(lowered, &catalog)
    } else {
        lowered
    };
    let mut params = Params::new();
    params.insert("v".into(), RuntimeValue::String(v.into()));
    let mut out: Vec<String> = execute(&plan, &snap, &params)
        .await
        .unwrap()
        .into_iter()
        .map(|row| match row.get("k") {
            Some(RuntimeValue::String(s)) => s.clone(),
            other => panic!("k: {other:?}"),
        })
        .collect();
    out.sort();
    out
}

#[tokio::test]
async fn exists_over_label_agnostic_anchor_matches_unrewritten_plan() {
    let w = fixture().await;
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let q_yes = "MATCH (n {k: $v}) WHERE EXISTS { MATCH (n)-[:R]->() } RETURN n.k AS k";
    let q_no = "MATCH (n {k: $v}) WHERE NOT EXISTS { MATCH (n)-[:R]->() } RETURN n.k AS k";
    let q_yes_labelled = "MATCH (n:A {k: $v}) WHERE EXISTS { MATCH (n)-[:R]->() } RETURN n.k AS k";
    let plan = optimize(lower(&parse(q_yes).unwrap()).unwrap(), &catalog);
    let text = explain(&plan);
    assert!(
        text.contains("NodeByPropertyValue"),
        "the anchor must be the label-agnostic index lookup for this test to mean anything:\n{text}"
    );
    assert!(
        !text.contains("label=\"\"") && !text.contains("NodeScan(:)"),
        "no inner scan of the empty sentinel label:\n{text}"
    );
    for v in ["x", "y", "z", "w", "missing"] {
        let yes = ks(&w, q_yes, v, true).await;
        let no = ks(&w, q_no, v, true).await;
        assert_eq!(yes, ks(&w, q_yes, v, false).await, "EXISTS v={v}");
        assert_eq!(no, ks(&w, q_no, v, false).await, "NOT EXISTS v={v}");
        assert_eq!(yes, ks(&w, q_yes_labelled, v, true).await, "labelled v={v}");
        let expected_yes: Vec<String> = match v {
            "x" | "z" | "w" => vec![v.to_string()],
            _ => vec![],
        };
        let expected_no: Vec<String> = match v {
            "y" => vec!["y".to_string()],
            _ => vec![],
        };
        assert_eq!(yes, expected_yes, "EXISTS v={v}");
        assert_eq!(no, expected_no, "NOT EXISTS v={v}");
    }
}

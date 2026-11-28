//! 3.6 fddl field items, end to end over a real writer on an in-memory store:
//!
//! * `DROP CONSTRAINT` removes a uniqueness constraint and its backing flag,
//!   is durable across a reopen, leaves a pinned reader unaffected, and the
//!   constraint can be created again afterwards;
//! * `db.labels()` / `db.relationshipTypes()` stop listing a name whose last
//!   element was deleted, keep one that still has an index or constraint;
//! * `MERGE` without a unique constraint matches or creates through a
//!   key-column lookup (not a whole-label scan), with the same answer as
//!   `MATCH`, including duplicates and rows staged earlier in the statement.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::cost::StatsCatalog;
use namidb_query::{execute, execute_write, lower, optimize, parse, Params, RuntimeValue};
use namidb_storage::{DropConstraintTarget, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn plan_for(writer: &WriterSession, query: &str) -> namidb_query::LogicalPlan {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    drop(snapshot);
    optimize(lower(&parse(query).unwrap()).unwrap(), &catalog)
}

async fn write(
    writer: &mut WriterSession,
    query: &str,
    params: &Params,
) -> Result<namidb_query::WriteOutcome, namidb_query::ExecError> {
    let plan = plan_for(writer, query);
    execute_write(&plan, writer, params).await
}

async fn count_on(snapshot: &namidb_storage::Snapshot<'_>, query: &str) -> i64 {
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    let rows = execute(&plan, snapshot, &Params::new()).await.unwrap();
    match rows[0].get("c") {
        Some(RuntimeValue::Integer(c)) => *c,
        other => panic!("expected a count, got {other:?}"),
    }
}

async fn count(writer: &WriterSession, query: &str) -> i64 {
    let snapshot = writer.snapshot();
    count_on(&snapshot, query).await
}

fn no_params() -> Params {
    Params::new()
}

#[tokio::test]
async fn drop_constraint_is_durable_reader_safe_and_recreatable() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut writer = WriterSession::open(store.clone(), paths("fddl-drop"))
        .await
        .unwrap();
    let key = vec!["key".to_string()];
    writer
        .create_unique_constraint_named(Some("uq_a_key"), "A", &key, false)
        .await
        .unwrap();
    write(&mut writer, "CREATE (:A {key: 'x', n: 1})", &no_params())
        .await
        .unwrap();
    assert!(
        write(&mut writer, "CREATE (:A {key: 'x', n: 2})", &no_params())
            .await
            .is_err(),
        "the constraint rejects a duplicate"
    );
    // Put the constrained row (and its unique sidecar) into an SST.
    let schema = writer.schema().clone();
    writer.flush(schema).await.unwrap();

    // A reader pinned before the drop.
    let pinned = writer.owned_snapshot();

    let version = writer
        .drop_unique_constraint(
            DropConstraintTarget {
                name: Some("uq_a_key"),
                label: None,
                properties: &[],
            },
            false,
        )
        .await
        .unwrap();
    assert!(writer.schema().constraints().is_empty());
    assert!(!writer.schema().label("A").unwrap().properties[0].unique);

    // The pinned reader still answers from its own snapshot.
    assert_eq!(
        count_on(
            &pinned.borrow(),
            "MATCH (n:A {key: 'x'}) RETURN count(n) AS c"
        )
        .await,
        1
    );

    // Duplicates are allowed now, and a lookup sees both.
    write(&mut writer, "CREATE (:A {key: 'x', n: 2})", &no_params())
        .await
        .unwrap();
    assert_eq!(
        count(&writer, "MATCH (n:A {key: 'x'}) RETURN count(n) AS c").await,
        2
    );

    // Missing: an error, or a no-op with IF EXISTS.
    let target = DropConstraintTarget {
        name: Some("uq_a_key"),
        label: None,
        properties: &[],
    };
    assert!(writer.drop_unique_constraint(target, false).await.is_err());
    let same = writer.drop_unique_constraint(target, true).await.unwrap();
    assert_eq!(same, writer.manifest_version());
    assert!(same >= version);

    // Durable: a reopened session sees the drop.
    drop(writer);
    let mut writer = WriterSession::open(store.clone(), paths("fddl-drop"))
        .await
        .unwrap();
    assert!(writer.schema().constraints().is_empty());
    assert!(!writer.schema().label("A").unwrap().properties[0].unique);
    assert_eq!(
        count(&writer, "MATCH (n:A {key: 'x'}) RETURN count(n) AS c").await,
        2
    );

    // Re-creating validates the data: refused while the duplicate exists.
    assert!(writer
        .create_unique_constraint_named(Some("uq_a_key"), "A", &key, false)
        .await
        .is_err());
    write(
        &mut writer,
        "MATCH (n:A {n: 2}) DETACH DELETE n",
        &no_params(),
    )
    .await
    .unwrap();
    writer
        .create_unique_constraint_named(Some("uq_a_key"), "A", &key, false)
        .await
        .unwrap();
    assert!(
        write(&mut writer, "CREATE (:A {key: 'x', n: 3})", &no_params())
            .await
            .is_err()
    );
    assert_eq!(
        count(&writer, "MATCH (n:A {key: 'x'}) RETURN count(n) AS c").await,
        1
    );

    // The definition form drops it too, and a composite one.
    writer
        .create_unique_constraint_named(None, "A", &["key".to_string(), "n".to_string()], false)
        .await
        .unwrap();
    writer
        .drop_unique_constraint(
            DropConstraintTarget {
                name: None,
                label: Some("A"),
                properties: &["n".to_string(), "key".to_string()],
            },
            false,
        )
        .await
        .unwrap();
    assert_eq!(writer.schema().constraints().len(), 1);
    // A name and a target that disagree are refused.
    assert!(writer
        .drop_unique_constraint(
            DropConstraintTarget {
                name: Some("uq_a_key"),
                label: Some("B"),
                properties: &key,
            },
            false,
        )
        .await
        .is_err());
    writer
        .drop_unique_constraint(
            DropConstraintTarget {
                name: None,
                label: Some("A"),
                properties: &key,
            },
            false,
        )
        .await
        .unwrap();
    assert!(writer.schema().constraints().is_empty());
}

fn names(rows: &[namidb_query::Row], column: &str) -> Vec<String> {
    rows.iter()
        .map(|row| match row.get(column) {
            Some(RuntimeValue::String(s)) => s.clone(),
            other => panic!("expected a string, got {other:?}"),
        })
        .collect()
}

async fn procedure(writer: &WriterSession, query: &str, column: &str) -> Vec<String> {
    let snapshot = writer.snapshot();
    let plan = lower(&parse(query).unwrap()).unwrap();
    let rows = execute(&plan, &snapshot, &Params::new()).await.unwrap();
    names(&rows, column)
}

#[tokio::test]
async fn schema_listing_drops_names_without_live_elements() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut writer = WriterSession::open(store, paths("fddl-listing"))
        .await
        .unwrap();
    write(
        &mut writer,
        "CREATE (:A {k: 1})-[:R]->(:B {k: 2}), (:C {k: 3})-[:S]->(:C {k: 4}), (:D {p: 'v'})",
        &no_params(),
    )
    .await
    .unwrap();
    writer
        .create_property_index_named(None, "D", "p", false)
        .await
        .unwrap();
    let schema = writer.schema().clone();
    writer.flush(schema).await.unwrap();
    assert_eq!(
        procedure(&writer, "CALL db.labels()", "label").await,
        ["A", "B", "C", "D"]
    );

    // Delete every A, B and D node (and so every R relationship).
    for label in ["A", "B", "D"] {
        write(
            &mut writer,
            &format!("MATCH (n:{label}) DETACH DELETE n"),
            &no_params(),
        )
        .await
        .unwrap();
    }
    // C is live; D has no node but keeps its index, so it stays (flagged).
    assert_eq!(
        procedure(&writer, "CALL db.labels()", "label").await,
        ["C", "D"]
    );
    let listed = writer.snapshot().listed_labels();
    let d = listed.iter().find(|l| l.name == "D").unwrap();
    assert!(d.is_empty() && d.defined);
    assert!(!listed.iter().find(|l| l.name == "C").unwrap().is_empty());
    // The executor-facing observed set is unchanged: it still fans out over
    // every name ever seen.
    assert!(writer
        .snapshot()
        .observed_labels()
        .contains(&"A".to_string()));

    // After a flush the tombstones are on disk; the answer is the same.
    let schema = writer.schema().clone();
    writer.flush(schema).await.unwrap();
    assert_eq!(
        procedure(&writer, "CALL db.labels()", "label").await,
        ["C", "D"]
    );
    // The relationship type whose last relationship was deleted is gone once
    // no SST holds a live row of it: R's only SST row is shadowed by a
    // tombstone until compaction, so it is listed until then, never hidden
    // while it may be live. S is live.
    let types = procedure(&writer, "CALL db.relationshipTypes()", "relationshipType").await;
    assert!(types.contains(&"S".to_string()));
    let schema = writer.schema().clone();
    writer.compact_l0(&schema).await.unwrap();
    assert_eq!(
        procedure(&writer, "CALL db.relationshipTypes()", "relationshipType").await,
        ["S"]
    );
    assert_eq!(
        procedure(&writer, "CALL db.labels()", "label").await,
        ["C", "D"]
    );
}

fn seed_items(writer: &mut WriterSession, n: usize) {
    for i in 0..n {
        writer
            .upsert_node(
                "Item",
                NodeId::new(),
                &NodeWriteRecord {
                    properties: BTreeMap::from([
                        ("k".into(), CoreValue::Str(format!("item-{i:06}"))),
                        ("num".into(), CoreValue::F64(i as f64)),
                        ("body".into(), CoreValue::Str("lorem ipsum ".repeat(64))),
                    ]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
}

fn str_param(name: &str, value: &str) -> Params {
    Params::from([(name.to_string(), RuntimeValue::String(value.into()))])
}

#[tokio::test]
async fn merge_without_a_constraint_matches_or_creates_by_key_lookup() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut writer = WriterSession::open(store, paths("fddl-merge"))
        .await
        .unwrap();
    seed_items(&mut writer, 2_000);
    writer.commit_batch().await.unwrap();
    let schema = writer.schema().clone();
    writer.flush(schema).await.unwrap();
    assert!(writer.schema().constraints().is_empty());

    let before = namidb_query::merge_lookup_stats();
    let merge = "MERGE (n:Item {k: $k}) ON MATCH SET n.seen = true ON CREATE SET n.fresh = true \
                 RETURN n.k AS k";

    // An existing key matches (no create), a new key creates once.
    let out = write(&mut writer, merge, &str_param("k", "item-001234"))
        .await
        .unwrap();
    assert_eq!((out.nodes_created, out.rows.len()), (0, 1));
    let out = write(&mut writer, merge, &str_param("k", "new-key"))
        .await
        .unwrap();
    assert_eq!((out.nodes_created, out.rows.len()), (1, 1));
    let out = write(&mut writer, merge, &str_param("k", "new-key"))
        .await
        .unwrap();
    assert_eq!((out.nodes_created, out.rows.len()), (0, 1));
    assert_eq!(
        count(
            &writer,
            "MATCH (n:Item {k: 'new-key'}) RETURN count(n) AS c"
        )
        .await,
        1
    );
    assert_eq!(
        count(
            &writer,
            "MATCH (n:Item {k: 'item-001234', seen: true}) RETURN count(n) AS c"
        )
        .await,
        1
    );

    // Within one statement, a later row matches the node an earlier row
    // created (read-your-own-writes), so a repeated key creates once.
    let rows = Params::from([(
        "ks".to_string(),
        RuntimeValue::List(
            ["z", "z", "item-000007", "z"]
                .iter()
                .map(|k| RuntimeValue::String(k.to_string()))
                .collect(),
        ),
    )]);
    let out = write(
        &mut writer,
        "UNWIND $ks AS k MERGE (n:Item {k: k}) RETURN n.k AS k",
        &rows,
    )
    .await
    .unwrap();
    assert_eq!((out.nodes_created, out.rows.len()), (1, 4));

    // Without a constraint duplicates made by CREATE are all matched, and
    // every match gets ON MATCH.
    write(
        &mut writer,
        "CREATE (:Item {k: 'dup'}), (:Item {k: 'dup'})",
        &no_params(),
    )
    .await
    .unwrap();
    let out = write(
        &mut writer,
        "MERGE (n:Item {k: 'dup'}) ON MATCH SET n.hit = 1 RETURN n.k AS k",
        &no_params(),
    )
    .await
    .unwrap();
    assert_eq!((out.nodes_created, out.rows.len()), (0, 2));
    assert_eq!(
        count(
            &writer,
            "MATCH (n:Item {k: 'dup', hit: 1}) RETURN count(n) AS c"
        )
        .await,
        2
    );

    // Cypher numeric equality: an integer key matches a stored float.
    let out = write(
        &mut writer,
        "MERGE (n:Item {num: 42}) RETURN n.k AS k",
        &no_params(),
    )
    .await
    .unwrap();
    assert_eq!((out.nodes_created, out.rows.len()), (0, 1));
    // Two keys: both must match.
    let out = write(
        &mut writer,
        "MERGE (n:Item {k: 'item-000042', num: 43}) RETURN n.k AS k",
        &no_params(),
    )
    .await
    .unwrap();
    assert_eq!(out.nodes_created, 1, "no node has both values");

    // Differential: MERGE's matched set equals MATCH's for the same pattern.
    for key in ["item-000000", "item-001999", "dup", "z", "absent"] {
        let matched = count(
            &writer,
            &format!("MATCH (n:Item {{k: '{key}'}}) RETURN count(n) AS c"),
        )
        .await;
        let out = write(
            &mut writer,
            "MERGE (n:Item {k: $k}) RETURN n.k AS k",
            &str_param("k", key),
        )
        .await
        .unwrap();
        if matched == 0 {
            assert_eq!((out.nodes_created, out.rows.len()), (1, 1), "{key}");
        } else {
            assert_eq!(
                (out.nodes_created, out.rows.len() as i64),
                (0, matched),
                "{key}"
            );
        }
    }

    // Every lookup above took the key-column route, none the whole-label
    // scan of every property.
    let after = namidb_query::merge_lookup_stats();
    assert!(after.pushdown_scan > before.pushdown_scan);
    assert_eq!(after.full_scan, before.full_scan);
}

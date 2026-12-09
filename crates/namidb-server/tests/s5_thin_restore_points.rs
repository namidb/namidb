//! Thin restore points, end to end through Cypher: a namespace with every
//! index kind (unique, equality, composite, relationship) and the edge point
//! index churns inside its restore point window; every version is restored
//! once before thinning (the reference) and once after, and every query kind
//! that reads an accelerator (unique and equality lookups, `IN` and ranges,
//! composite and relationship index lookups, edge point reads, node
//! hydration and schemaless properties, full scans) must answer the same on
//! both copies.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use namidb_core::{NamespaceId, NodeId, Value};
use namidb_query::{execute, parse as cypher_parse, plan as build_plan, Params, StatsCatalog};
use namidb_storage::flush::{EdgeWriteRecord, NodeWriteRecord};
use namidb_storage::ingest::CommitOutcome;
use namidb_storage::{
    sweep_orphans_with, ManifestStore, NamespacePaths, OwnedSnapshot, SweepOptions, ThinOptions,
    WriterSession,
};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const PEOPLE: u32 = 30;
const CITIES: [&str; 3] = ["quito", "lima", "cuenca"];

fn ns(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn id(n: u32) -> NodeId {
    let mut bytes = [0u8; 16];
    bytes[12..].copy_from_slice(&n.to_be_bytes());
    NodeId::from_uuid(uuid::Uuid::from_bytes(bytes))
}

fn person(n: u32, round: i64) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([
            ("uid".to_string(), Value::Str(format!("u{n}"))),
            (
                "city".to_string(),
                Value::Str(CITIES[(n as usize + round as usize) % 3].into()),
            ),
            (
                "age".to_string(),
                Value::I64(20 + (n as i64 * 7 + round) % 40),
            ),
            ("note".to_string(), Value::Str(format!("n{n}-r{round}"))),
        ]),
        schema_version: 1,
        ..Default::default()
    }
}

async fn commit(session: &mut WriterSession) -> u64 {
    match session.commit_batch().await.unwrap() {
        CommitOutcome::Committed {
            manifest_version, ..
        } => manifest_version,
        other => panic!("expected a commit, got {other:?}"),
    }
}

const QUERIES: &[&str] = &[
    // Unique lookup (paged `.idx_` or its `.bin`), node hydration (locator)
    // and a schemaless property (property pages).
    "MATCH (p:Person {uid: 'u5'}) RETURN p.uid AS uid, p.city AS city, p.age AS age, p.note AS note",
    "MATCH (p:Person) WHERE p.uid IN ['u1', 'u2', 'u9', 'u17'] RETURN p AS p ORDER BY p.uid",
    // Equality index: equality, IN, range.
    "MATCH (p:Person) WHERE p.city = 'lima' RETURN p.uid AS uid, p.note AS note ORDER BY uid",
    "MATCH (p:Person) WHERE p.city IN ['quito', 'cuenca'] RETURN p.uid AS uid ORDER BY uid",
    "MATCH (p:Person) WHERE p.age >= 30 AND p.age < 45 RETURN p.uid AS uid, p.age AS age ORDER BY uid",
    "MATCH (p:Person) WHERE p.age = 27 RETURN p.uid AS uid ORDER BY uid",
    // Composite index.
    "MATCH (p:Person {city: 'lima', age: 41}) RETURN p.uid AS uid ORDER BY uid",
    "MATCH (p:Person) WHERE p.city = 'quito' AND p.age = 34 RETURN p.uid AS uid ORDER BY uid",
    // Relationship index: equality and range.
    "MATCH (a:Person)-[r:KNOWS]->(b:Person) WHERE r.w = 12 RETURN a.uid AS a, b.uid AS b ORDER BY a, b",
    "MATCH (a:Person)-[r:KNOWS]->(b:Person) WHERE r.w >= 20 AND r.w < 40 RETURN a.uid AS a, b.uid AS b, r.w AS w ORDER BY a, b, w",
    // Edge point reads between two known nodes.
    "MATCH (a:Person {uid: 'u3'})-[r:KNOWS]->(b:Person {uid: 'u4'}) RETURN r.w AS w ORDER BY w",
    "MATCH (a:Person {uid: 'u8'})-[r:KNOWS]->(b:Person {uid: 'u9'}) RETURN r.w AS w ORDER BY w",
    // Expansion from an indexed node, hydrating the neighbours.
    "MATCH (a:Person {uid: 'u7'})-[:KNOWS]->(b:Person) RETURN b.uid AS b, b.note AS note ORDER BY b",
    "MATCH (a:Person)<-[:KNOWS]-(b:Person {uid: 'u6'}) RETURN a.uid AS a ORDER BY a",
    // Full scans.
    "MATCH (p:Person) RETURN count(p) AS c, sum(p.age) AS s, min(p.note) AS n, max(p.uid) AS u",
    "MATCH (a:Person)-[r:KNOWS]->(b:Person) RETURN count(r) AS c, sum(r.w) AS s",
];

async fn answers(snapshot: &OwnedSnapshot) -> Vec<String> {
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let borrowed = snapshot.borrow();
    let mut out = Vec::with_capacity(QUERIES.len());
    for q in QUERIES {
        let parsed = cypher_parse(q).unwrap_or_else(|e| panic!("parse {q}: {e:?}"));
        let plan = build_plan(&parsed, &catalog).unwrap_or_else(|e| panic!("plan {q}: {e:?}"));
        let rows = execute(&plan, &borrowed, &Params::new())
            .await
            .unwrap_or_else(|e| panic!("execute {q}: {e:?}"));
        out.push(format!("{rows:?}"));
    }
    out
}

/// Copy `version` into a fresh store and answer every query on it.
async fn restore_and_answer(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    version: u64,
) -> (Vec<String>, namidb_storage::Manifest) {
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dst: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let dst_paths = ns(&format!("s5-restored-{n}"));
    namidb_storage::copy_namespace_snapshot(
        store.clone(),
        paths.clone(),
        dst.clone(),
        dst_paths.clone(),
        Some(version),
        false,
        true,
    )
    .await
    .unwrap_or_else(|e| panic!("restore v{version}: {e}"));
    let session = WriterSession::open(dst, dst_paths).await.unwrap();
    let manifest = namidb_storage::Manifest::clone(&session.snapshot().manifest().manifest);
    (answers(&session.owned_snapshot()).await, manifest)
}

fn thin(now: chrono::DateTime<chrono::Utc>) -> SweepOptions {
    SweepOptions {
        now: Some(now),
        thin: Some(ThinOptions {
            grace: Duration::from_secs(3600),
            max_deletes: 50_000,
        }),
        ..SweepOptions::new(u64::MAX, Duration::ZERO, 4, true)
    }
}

/// How many optional accelerators a manifest references, by kind.
fn accelerator_counts(m: &namidb_storage::Manifest) -> [usize; 4] {
    let mut c = [0; 4];
    for d in &m.ssts {
        c[0] += usize::from(d.node_locator.is_some());
        c[1] += usize::from(
            d.node_locator
                .as_ref()
                .is_some_and(|l| l.property_pages.is_some()),
        );
        c[2] += d
            .unique_property_indices
            .iter()
            .filter(|u| u.paged.is_some())
            .count()
            + d.equality_property_indices
                .iter()
                .filter(|e| e.paged.is_some())
                .count();
        c[3] += usize::from(d.path.ends_with(".ep.csr"));
    }
    c
}

#[tokio::test]
async fn thinned_restore_points_answer_every_query_kind_like_the_unthinned_ones() {
    // Half the rounds flush with the legacy index body opted out, so their
    // `.idx_` / `.eqidx_` `.pidx` files are primary (no `.bin`): thinning
    // must keep them. The other half keep both bodies.
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = ns("s5-cypher");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let mut session = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();
    session
        .create_unique_constraint("Person", "uid")
        .await
        .unwrap();
    session
        .create_property_index("Person", "city")
        .await
        .unwrap();
    session
        .create_property_index("Person", "age")
        .await
        .unwrap();
    session
        .create_composite_index_named(None, "Person", &["city".into(), "age".into()], false)
        .await
        .unwrap();
    session
        .create_relationship_index_named(None, "KNOWS", "w", false)
        .await
        .unwrap();
    namidb_storage::restore_point::refresh_restore_point_lease_at(
        &ms,
        Duration::from_secs(7 * 86_400),
        Duration::from_secs(900),
        chrono::Utc::now(),
    )
    .await
    .unwrap()
    .expect("window lease");
    let mut versions = vec![session.manifest_version()];
    for round in 0..8i64 {
        for k in 0..10u32 {
            let n = 1 + (round as u32 * 7 + k) % PEOPLE;
            let m = 1 + (n % PEOPLE);
            session
                .upsert_node("Person", id(n), &person(n, round))
                .unwrap();
            session
                .upsert_node("Person", id(m), &person(m, round))
                .unwrap();
            session
                .upsert_edge(
                    "KNOWS",
                    id(n),
                    id(m),
                    &EdgeWriteRecord {
                        properties: BTreeMap::from([(
                            "w".to_string(),
                            Value::I64(round * 6 + k as i64),
                        )]),
                        schema_version: 1,
                    },
                )
                .unwrap();
        }
        versions.push(commit(&mut session).await);
        if round > 1 {
            session
                .tombstone_edge("KNOWS", id(round as u32), id(round as u32 + 1))
                .unwrap();
            versions.push(commit(&mut session).await);
        }
        if round % 4 >= 2 {
            std::env::set_var("NAMIDB_LEGACY_PROPERTY_INDEX_MAX_BYTES", "0");
        } else {
            std::env::remove_var("NAMIDB_LEGACY_PROPERTY_INDEX_MAX_BYTES");
        }
        let schema = session.snapshot().manifest().manifest.schema.clone();
        session.flush(schema.clone()).await.unwrap();
        versions.push(session.manifest_version());
        if round % 2 == 1 {
            session.compact_l0(&schema).await.unwrap();
            versions.push(session.manifest_version());
        }
    }
    std::env::remove_var("NAMIDB_LEGACY_PROPERTY_INDEX_MAX_BYTES");
    session
        .upsert_node("Person", id(2), &person(2, 99))
        .unwrap();
    versions.push(commit(&mut session).await);
    versions.dedup();

    // The reference: every version restored before anything is thinned.
    let mut reference = Vec::new();
    for v in &versions {
        reference.push(restore_and_answer(&store, &paths, *v).await);
    }

    let t0 = chrono::Utc::now();
    let marked = sweep_orphans_with(&ms, thin(t0)).await.unwrap();
    assert!(marked.thin_marked > 0, "{marked:?}");
    let deleted = sweep_orphans_with(&ms, thin(t0 + chrono::Duration::minutes(61)))
        .await
        .unwrap();
    assert_eq!(deleted.thin_deleted, marked.thin_marked, "{deleted:?}");

    let mut lost = [0usize; 4];
    for (v, (want, unthinned)) in versions.iter().zip(&reference) {
        let (got, thinned) = restore_and_answer(&store, &paths, *v).await;
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                g, w,
                "v{v}: {} answered differently after thinning",
                QUERIES[i]
            );
        }
        let (a, b) = (accelerator_counts(unthinned), accelerator_counts(&thinned));
        for k in 0..4 {
            lost[k] += a[k].saturating_sub(b[k]);
        }
    }
    // Restores really ran without the accelerators: locators, property pages
    // and paged indexes went missing from thinned restore points (the edge
    // point index has no descriptor; its object is checked below).
    assert!(lost[0] > 0, "no restore point lost a node locator");
    assert!(lost[1] > 0, "no restore point lost its property pages");
    assert!(lost[2] > 0, "no restore point lost a paged index");
    assert!(
        deleted
            .classes
            .iter()
            .any(|c| c.reason == "thinned" && c.objects > 0),
        "{deleted:?}"
    );
    drop(session);
}

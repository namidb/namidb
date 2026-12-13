//! Thin restore points ([`SweepOptions::thin`]): the mark-then-delete pass
//! over the optional accelerators of SSTs outside the live set, inside the
//! restore point window.
//!
//! The store is in memory and every object carries a real write time, so the
//! tests drive time through [`SweepOptions::now`]: a pass "an hour later" is
//! a pass whose `now` is an hour after the marks were written.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use namidb_core::{NamespaceId, NodeId, Value};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use uuid::Uuid;

use super::*;
use crate::flush::{EdgeWriteRecord, NodeWriteRecord};
use crate::ingest::{CommitOutcome, WriterSession};
use crate::paths::{accelerator_kind, AcceleratorKind, NamespacePaths};
use crate::pin::{PinLease, PinScope};
use crate::read::Snapshot;
use crate::restore_point::{refresh_restore_point_lease_at, resolve_restore_point_at, AsOf};

const HOUR: Duration = Duration::from_secs(3600);
const GRACE: Duration = HOUR;

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn id(n: u32) -> NodeId {
    let mut bytes = [0u8; 16];
    bytes[12..].copy_from_slice(&n.to_be_bytes());
    NodeId::from_uuid(Uuid::from_bytes(bytes))
}

const CITIES: [&str; 3] = ["quito", "lima", "cuenca"];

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
            ("name".to_string(), Value::Str(format!("p{n}-r{round}"))),
            // Not declared anywhere: a schemaless property.
            ("note".to_string(), Value::Str(format!("note {n} {round}"))),
        ]),
        schema_version: 1,
        ..Default::default()
    }
}

fn knows(w: i64) -> EdgeWriteRecord {
    EdgeWriteRecord {
        properties: BTreeMap::from([("w".to_string(), Value::I64(w))]),
        schema_version: 1,
    }
}

const PEOPLE: u32 = 24;

/// The logical content of a namespace: every Person row and every KNOWS edge.
#[derive(Debug, Clone, PartialEq, Eq)]
struct State {
    nodes: Vec<(NodeId, BTreeMap<String, String>)>,
    edges: Vec<(NodeId, NodeId, String)>,
}

async fn state_of(snapshot: &Snapshot<'_>) -> State {
    let mut nodes: Vec<_> = snapshot
        .scan_label("Person")
        .await
        .unwrap()
        .into_iter()
        .map(|n| {
            let props = n
                .properties
                .iter()
                .map(|(k, v)| (k.to_string(), format!("{v:?}")))
                .collect();
            (n.id, props)
        })
        .collect();
    nodes.sort_by_key(|(id, _)| *id);
    let mut edges = Vec::new();
    for n in 1..=PEOPLE {
        for e in snapshot.out_edges("KNOWS", id(n)).await.unwrap().edges {
            edges.push((e.src, e.dst, format!("{:?}", e.properties)));
        }
    }
    edges.sort();
    State { nodes, edges }
}

async fn commit(session: &mut WriterSession) -> u64 {
    match session.commit_batch().await.unwrap() {
        CommitOutcome::Committed {
            manifest_version, ..
        } => manifest_version,
        other => panic!("expected a commit, got {other:?}"),
    }
}

/// Open a namespace with every index kind (unique, equality, composite,
/// relationship), open its restore point window, then write `rounds` rounds
/// of updates, deletes and edges, each flushed, with a compaction every
/// other round, so most SSTs (and their accelerators) leave the live set
/// inside the window. Returns the session and the expected state at every
/// version published after the window opened.
async fn build(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    rounds: i64,
) -> (WriterSession, Vec<(u64, State)>) {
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
    let ms = ManifestStore::new(store.clone(), paths.clone());
    refresh_restore_point_lease_at(
        &ms,
        7 * 24 * HOUR,
        15 * 60 * Duration::from_secs(1),
        Utc::now(),
    )
    .await
    .unwrap()
    .expect("window lease");
    let mut history = vec![(
        session.manifest_version(),
        state_of(&session.snapshot()).await,
    )];
    for round in 0..rounds {
        for k in 0..8u32 {
            let n = 1 + (round as u32 * 5 + k) % PEOPLE;
            session
                .upsert_node("Person", id(n), &person(n, round))
                .unwrap();
            let m = 1 + (n % PEOPLE);
            session
                .upsert_node("Person", id(m), &person(m, round))
                .unwrap();
            session
                .upsert_edge("KNOWS", id(n), id(m), &knows(round * 10 + k as i64))
                .unwrap();
        }
        let v = commit(&mut session).await;
        history.push((v, state_of(&session.snapshot()).await));
        if round > 0 {
            let gone = 1 + (round as u32 * 3) % PEOPLE;
            session.tombstone_node("Person", id(gone)).unwrap();
            let v = commit(&mut session).await;
            history.push((v, state_of(&session.snapshot()).await));
        }
        let schema = session.snapshot().manifest().manifest.schema.clone();
        session.flush(schema.clone()).await.unwrap();
        history.push((
            session.manifest_version(),
            state_of(&session.snapshot()).await,
        ));
        if round % 2 == 1 {
            session.compact_l0(&schema).await.unwrap();
            history.push((
                session.manifest_version(),
                state_of(&session.snapshot()).await,
            ));
        }
    }
    // A last unflushed commit: the newest points live partly in the WAL.
    session
        .upsert_node("Person", id(1), &person(1, 99))
        .unwrap();
    let v = commit(&mut session).await;
    history.push((v, state_of(&session.snapshot()).await));
    history.dedup_by_key(|(v, _)| *v);
    (session, history)
}

/// Copy the source at `version` into a fresh store and read it back.
async fn restored(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    version: u64,
) -> crate::Result<(State, crate::manifest::Manifest)> {
    static RESTORES: AtomicUsize = AtomicUsize::new(0);
    let n = RESTORES.fetch_add(1, Ordering::Relaxed);
    let dst: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let dst_paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("thin-restored-{n}")).unwrap(),
    );
    crate::copy_namespace_snapshot(
        store.clone(),
        paths.clone(),
        dst.clone(),
        dst_paths.clone(),
        Some(version),
        false,
        true,
    )
    .await?;
    let session = WriterSession::open(dst, dst_paths).await?;
    let state = state_of(&session.snapshot()).await;
    let manifest = crate::manifest::Manifest::clone(&session.snapshot().manifest().manifest);
    Ok((state, manifest))
}

fn thin_options(now: chrono::DateTime<Utc>, delete: bool, max_deletes: usize) -> SweepOptions {
    SweepOptions {
        now: Some(now),
        thin: Some(ThinOptions {
            grace: GRACE,
            max_deletes,
        }),
        ..SweepOptions::new(u64::MAX, Duration::ZERO, 4, delete)
    }
}

/// Every object under the namespace's `sst/`, by namespace-relative path.
async fn sst_objects(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
) -> BTreeMap<String, u64> {
    let root = Path::from(format!("{}/sst", paths.namespace_prefix().as_ref()));
    let prefix = format!("{}/", paths.namespace_prefix().as_ref());
    store
        .list(Some(&root))
        .map_ok(|meta| {
            (
                meta.location
                    .as_ref()
                    .strip_prefix(&prefix)
                    .unwrap()
                    .to_owned(),
                meta.size,
            )
        })
        .try_collect()
        .await
        .unwrap()
}

async fn marks(store: &Arc<dyn ObjectStore>, paths: &NamespacePaths) -> Vec<ObjectMeta> {
    store
        .list(Some(&paths.gc_marks_dir()))
        .try_collect()
        .await
        .unwrap()
}

/// The accelerator kind of a namespace-relative `sst/level<N>/<file>` given
/// the full listing.
fn kind_in(listing: &BTreeMap<String, u64>, relative: &str) -> Option<AcceleratorKind> {
    let (dir, file) = relative.rsplit_once('/').unwrap();
    let siblings: std::collections::HashSet<String> = listing
        .keys()
        .filter_map(|p| p.rsplit_once('/'))
        .filter(|(d, _)| *d == dir)
        .map(|(_, f)| f.to_owned())
        .collect();
    accelerator_kind(file, &siblings)
}

/// Every path that versions `range` of the namespace reference, with the
/// role each one is named in (`true` = mandatory).
async fn referenced(
    ms: &ManifestStore,
    versions: impl IntoIterator<Item = u64>,
) -> HashMap<String, bool> {
    let mut out: HashMap<String, bool> = HashMap::new();
    for v in versions {
        let Ok(m) = ms.load_manifest_at(v).await else {
            continue;
        };
        for d in &m.ssts {
            let mandatory: std::collections::HashSet<String> =
                descriptor_mandatory_paths(d).into_iter().collect();
            for p in descriptor_object_paths(d) {
                let entry = out.entry(p.clone()).or_insert(false);
                *entry |= mandatory.contains(&p);
            }
        }
    }
    out
}

/// The full flow: mark, wait out the grace, delete; then every restore point
/// of the window restores row for row, the oldest second included, and a
/// compaction of a restored namespace writes its accelerators again.
#[tokio::test]
async fn thinning_marks_then_deletes_and_every_point_restores_exactly() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-flow");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let (session, history) = build(&store, &paths, 6).await;
    assert!(history.len() > 15, "{}", history.len());

    let before = sst_objects(&store, &paths).await;
    let kinds: BTreeSet<_> = before
        .keys()
        .filter_map(|p| kind_in(&before, p))
        .map(|k| format!("{k:?}"))
        .collect();
    // The workload produces every accelerator kind, and every primary
    // `.pidx` kind the classifier must leave alone.
    for k in ["NodeLocator", "EdgePoint", "PagedPropertyIndex"] {
        assert!(kinds.contains(k), "no {k} in the store: {kinds:?}");
    }
    for marker in [".eqtix_", ".rixidx_", ".labelidx.pidx"] {
        assert!(
            before.keys().any(|p| p.contains(marker)),
            "no {marker} in the store"
        );
    }

    let t0 = Utc::now();
    // Pass 1: marks, deletes nothing.
    let first = sweep_orphans_with(&ms, thin_options(t0, true, 50_000))
        .await
        .unwrap();
    assert!(first.thin_candidates > 0, "{first:?}");
    assert_eq!(first.thin_marked, first.thin_candidates, "{first:?}");
    assert_eq!(first.thin_deleted, 0, "{first:?}");
    assert_eq!(marks(&store, &paths).await.len(), 1);
    // Pass 2, inside the grace: nothing new to mark, nothing deleted.
    let second = sweep_orphans_with(
        &ms,
        thin_options(t0 + chrono::Duration::minutes(30), true, 50_000),
    )
    .await
    .unwrap();
    assert_eq!(second.thin_marked, 0, "{second:?}");
    assert_eq!(second.thin_deleted, 0, "{second:?}");
    assert_eq!(second.thin_marks_pending, 1, "{second:?}");
    // The restore points still have every accelerator: copy them now as
    // the unthinned reference.
    let mut reference = Vec::new();
    for (version, expected) in &history {
        let (state, manifest) = restored(&store, &paths, *version).await.unwrap();
        assert_eq!(&state, expected, "unthinned v{version}");
        reference.push((*version, manifest));
    }
    // Pass 3, past the grace: deletes what was marked, drops the mark.
    let third = sweep_orphans_with(
        &ms,
        thin_options(Utc::now() + chrono::Duration::minutes(61), true, 50_000),
    )
    .await
    .unwrap();
    assert_eq!(third.thin_deleted, first.thin_marked, "{third:?}");
    assert_eq!(
        third.thin_bytes_deleted, first.thin_candidate_bytes,
        "{third:?}"
    );
    assert!(marks(&store, &paths).await.is_empty());
    let after = sst_objects(&store, &paths).await;
    let gone: Vec<&String> = before.keys().filter(|p| !after.contains_key(*p)).collect();
    assert_eq!(gone.len(), third.thin_deleted, "only thinning deleted");
    let current = ms.load_current().await.unwrap().manifest;
    let live = referenced(&ms, [current.version]).await;
    for path in &gone {
        assert!(
            kind_in(&before, path).is_some(),
            "{path} is not an accelerator"
        );
        assert!(!live.contains_key(*path), "{path} is live");
        for marker in [
            ".eqtix_",
            ".rixidx_",
            ".labelidx",
            ".bin",
            ".parquet",
            ".csr",
        ] {
            assert!(
                !path.ends_with(marker) && !path.contains(&format!("{marker}_")),
                "{path}"
            );
        }
    }
    let gone_kinds: BTreeSet<_> = gone
        .iter()
        .filter_map(|p| kind_in(&before, p))
        .map(|k| format!("{k:?}"))
        .collect();
    for k in ["NodeLocator", "EdgePoint", "PagedPropertyIndex"] {
        assert!(gone_kinds.contains(k), "no {k} thinned: {gone_kinds:?}");
    }
    // Every primary and mandatory file is still there.
    for (path, _) in before.iter().filter(|(p, _)| kind_in(&before, p).is_none()) {
        assert!(after.contains_key(path), "{path} was deleted");
    }
    // A fourth pass finds nothing left to do.
    let fourth = sweep_orphans_with(
        &ms,
        thin_options(Utc::now() + chrono::Duration::minutes(130), true, 50_000),
    )
    .await
    .unwrap();
    assert_eq!(fourth.thin_candidates, 0, "{fourth:?}");
    assert_eq!(fourth.thin_deleted, 0, "{fourth:?}");

    // Every restore point restores row for row; the thinned ones without the
    // accelerators' descriptors.
    let mut cleared = 0usize;
    for ((version, expected), (_, unthinned)) in history.iter().zip(&reference) {
        let (state, manifest) = restored(&store, &paths, *version)
            .await
            .unwrap_or_else(|e| panic!("restore point v{version} broke: {e}"));
        assert_eq!(&state, expected, "thinned v{version}");
        let locators = |m: &crate::manifest::Manifest| {
            m.ssts.iter().filter(|d| d.node_locator.is_some()).count()
        };
        if locators(&manifest) < locators(unthinned) {
            cleared += 1;
        }
    }
    assert!(cleared > 0, "no restore point lost an accelerator");

    // The oldest second of the window.
    let window = crate::restore_point::restore_point_window(&ms)
        .await
        .unwrap();
    let oldest =
        match resolve_restore_point_at(&ms, AsOf::Time(window.earliest.created_at), Utc::now())
            .await
            .unwrap()
        {
            crate::restore_point::RestorePointResolution::Found(point) => point,
            other => panic!("oldest second not in the window: {other:?}"),
        };
    let expected = &history
        .iter()
        .rev()
        .find(|(v, _)| *v <= oldest.version)
        .unwrap()
        .1;
    let (state, _) = restored(&store, &paths, oldest.version).await.unwrap();
    assert_eq!(&state, expected, "oldest second");

    // A restored namespace rebuilds its accelerators on compaction.
    let mid = history[history.len() / 2].0;
    let dst: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let dst_paths = paths_named("thin-flow-rebuilt");
    crate::copy_namespace_snapshot(
        store.clone(),
        paths.clone(),
        dst.clone(),
        dst_paths.clone(),
        Some(mid),
        false,
        true,
    )
    .await
    .unwrap();
    let mut restored_session = WriterSession::open(dst, dst_paths).await.unwrap();
    let schema = restored_session
        .snapshot()
        .manifest()
        .manifest
        .schema
        .clone();
    restored_session
        .upsert_node("Person", id(2), &person(2, 77))
        .unwrap();
    commit(&mut restored_session).await;
    restored_session.flush(schema.clone()).await.unwrap();
    restored_session.compact_l0(&schema).await.unwrap();
    let rebuilt = restored_session.snapshot().manifest().manifest.clone();
    assert!(
        rebuilt
            .ssts
            .iter()
            .filter(|d| d.kind == crate::manifest::SstKind::Nodes)
            .all(|d| d.node_locator.is_some()),
        "compaction must write the locator again"
    );
    drop(session);
}

fn paths_named(name: &str) -> NamespacePaths {
    paths(name)
}

/// With the switch off the same store keeps every accelerator and no mark
/// is written, while a dry run with it on would thin some.
#[tokio::test]
async fn with_the_switch_off_nothing_changes() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-off");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let (_session, _history) = build(&store, &paths, 4).await;
    let off = |now| SweepOptions {
        now: Some(now),
        ..SweepOptions::new(u64::MAX, Duration::ZERO, 4, true)
    };
    let first = sweep_orphans_with(&ms, off(Utc::now())).await.unwrap();
    let kept = sst_objects(&store, &paths).await;
    for later in [1i64, 3, 48] {
        let report = sweep_orphans_with(&ms, off(Utc::now() + chrono::Duration::hours(later)))
            .await
            .unwrap();
        assert_eq!(
            (
                report.thin_candidates,
                report.thin_marked,
                report.thin_deleted,
                report.thin_due
            ),
            (0, 0, 0, 0),
            "{report:?}"
        );
        assert!(!report.classes.iter().any(|c| c.reason == "thinned"));
        assert_eq!(sst_objects(&store, &paths).await, kept);
    }
    assert!(marks(&store, &paths).await.is_empty());
    assert!(!first.classes.iter().any(|c| c.reason == "thinned"));
    // The same store has candidates: the switch is what kept them.
    let dry = sweep_orphans_with(
        &ms,
        thin_options(Utc::now() + chrono::Duration::hours(2), false, 50_000),
    )
    .await
    .unwrap();
    assert!(dry.thin_candidates > 0, "{dry:?}");
    assert!(
        marks(&store, &paths).await.is_empty(),
        "a dry run wrote a mark"
    );
    assert_eq!(sst_objects(&store, &paths).await, kept);
}

/// Without a restore point window nothing is thinned (and the history it
/// would keep is not kept at all).
#[tokio::test]
async fn without_a_window_nothing_is_thinned() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-nowindow");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let (_session, _history) = build(&store, &paths, 3).await;
    crate::restore_point::release_restore_point_lease(&ms)
        .await
        .unwrap();
    let report = sweep_orphans_with(&ms, thin_options(Utc::now(), true, 50_000))
        .await
        .unwrap();
    assert_eq!(report.thin_candidates, 0, "{report:?}");
    assert!(marks(&store, &paths).await.is_empty());
}

/// Young objects (an upload whose commit may be in flight) and objects
/// written before the window opened are never candidates.
#[tokio::test]
async fn young_and_pre_window_objects_are_not_candidates() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-age");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let (_session, _history) = build(&store, &paths, 4).await;
    // min_age 24 h at the real time: everything is younger.
    let young = SweepOptions {
        min_age: 24 * HOUR,
        ..thin_options(Utc::now(), true, 50_000)
    };
    let report = sweep_orphans_with(&ms, young).await.unwrap();
    assert_eq!(report.thin_candidates, 0, "{report:?}");
    // A window opened after everything was written: nothing is inside it
    // (with min_age 0 the write-time bound is the window's opening).
    let late_window = PinLease {
        version: ms.load_current().await.unwrap().manifest.version,
        expires_at_unix: Utc::now().timestamp() + 86_400,
        scope: PinScope::Window {
            since: Utc::now() + chrono::Duration::seconds(5),
        },
    };
    store
        .put(
            &paths.pin_object("restore-points"),
            PutPayload::from(serde_json::to_vec(&late_window).unwrap()),
        )
        .await
        .unwrap();
    let report = sweep_orphans_with(
        &ms,
        thin_options(Utc::now() + chrono::Duration::hours(1), false, 50_000),
    )
    .await
    .unwrap();
    assert_eq!(report.thin_candidates, 0, "{report:?}");
}

/// Accelerators of a version a point lease (a backup, clone or
/// point-in-time copy), a build lease (an index build's basis) or a floor
/// lease (a follower) holds survive every pass.
#[tokio::test]
async fn leased_and_build_basis_versions_keep_their_accelerators() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-leases");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let (_session, history) = build(&store, &paths, 6).await;
    let far = Utc::now().timestamp() + 10 * 86_400;
    let pick = |i: usize| history[i].0;
    let (point_v, build_v, floor_v) = (pick(3), pick(7), pick(history.len() - 6));
    for (name, version, scope) in [
        ("backup-thin-test", point_v, PinScope::Point),
        ("build-thin-test", build_v, PinScope::Point),
        ("follower-thin-test", floor_v, PinScope::Floor),
    ] {
        let lease = PinLease {
            version,
            expires_at_unix: far,
            scope,
        };
        store
            .put(
                &paths.pin_object(name),
                PutPayload::from(serde_json::to_vec(&lease).unwrap()),
            )
            .await
            .unwrap();
    }
    let t0 = Utc::now();
    sweep_orphans_with(&ms, thin_options(t0, true, 50_000))
        .await
        .unwrap();
    let report = sweep_orphans_with(
        &ms,
        thin_options(t0 + chrono::Duration::minutes(61), true, 50_000),
    )
    .await
    .unwrap();
    assert!(report.thin_deleted > 0, "{report:?}");
    let current = ms.load_current().await.unwrap().manifest.version;
    let held = referenced(&ms, [point_v, build_v].into_iter().chain(floor_v..=current)).await;
    let after = sst_objects(&store, &paths).await;
    for path in held.keys() {
        if path.starts_with("sst/") {
            assert!(
                after.contains_key(path),
                "{path} of a held version was deleted"
            );
        }
    }
    for (version, expected) in history
        .iter()
        .filter(|(v, _)| [point_v, build_v, floor_v].contains(v))
    {
        let (state, manifest) = restored(&store, &paths, *version).await.unwrap();
        assert_eq!(&state, expected, "held v{version}");
        let original = ms.load_manifest_at(*version).await.unwrap();
        assert_eq!(
            manifest
                .ssts
                .iter()
                .filter(|d| d.node_locator.is_some())
                .count(),
            original
                .ssts
                .iter()
                .filter(|d| d.node_locator.is_some())
                .count(),
            "held v{version} lost a locator"
        );
    }
}

/// A lease that lands between the mark and the delete keeps its paths (they
/// are live again when due), and the mark is dropped.
#[tokio::test]
async fn a_lease_between_mark_and_delete_keeps_its_paths() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-late-lease");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let (_session, history) = build(&store, &paths, 6).await;
    let t0 = Utc::now();
    let first = sweep_orphans_with(&ms, thin_options(t0, true, 50_000))
        .await
        .unwrap();
    assert!(first.thin_marked > 0);
    // A point-in-time copy of an old version starts now.
    let v = history[4].0;
    let lease = PinLease {
        version: v,
        expires_at_unix: Utc::now().timestamp() + 10 * 86_400,
        scope: PinScope::Point,
    };
    store
        .put(
            &paths.pin_object("backup-late"),
            PutPayload::from(serde_json::to_vec(&lease).unwrap()),
        )
        .await
        .unwrap();
    let held: Vec<String> = referenced(&ms, [v])
        .await
        .into_keys()
        .filter(|p| p.starts_with("sst/"))
        .collect();
    let report = sweep_orphans_with(
        &ms,
        thin_options(t0 + chrono::Duration::minutes(61), true, 50_000),
    )
    .await
    .unwrap();
    assert!(report.thin_skipped_live > 0, "{report:?}");
    assert!(report.thin_deleted < first.thin_marked, "{report:?}");
    let after = sst_objects(&store, &paths).await;
    for path in &held {
        assert!(
            after.contains_key(path),
            "{path} of the leased version was deleted"
        );
    }
    let (state, _) = restored(&store, &paths, v).await.unwrap();
    assert_eq!(state, history[4].1);
    assert!(marks(&store, &paths).await.is_empty());
}

/// A store that can fail deletes after `fail_after` successes, plant a lease
/// on the first delete, and count deletes.
#[derive(Debug, Default)]
struct FaultState {
    deletes: AtomicUsize,
    fail_after: AtomicUsize,
    /// Fail the deletion of a mark object (`gc/marks/`), as a crash after
    /// the last path was deleted and before the mark was.
    fail_marks: AtomicBool,
    lease_on_delete: std::sync::Mutex<Option<(Path, Bytes)>>,
}

#[derive(Debug)]
struct FaultStore {
    inner: Arc<dyn ObjectStore>,
    state: Arc<FaultState>,
}

impl FaultStore {
    fn new(inner: Arc<dyn ObjectStore>) -> Arc<Self> {
        let state = FaultState::default();
        state.fail_after.store(usize::MAX, Ordering::SeqCst);
        Arc::new(Self {
            inner,
            state: Arc::new(state),
        })
    }
}

impl std::fmt::Display for FaultStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FaultStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for FaultStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }
    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }
    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
    }
    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        let state = self.state.clone();
        let inner = self.inner.clone();
        locations
            .then(move |location| {
                let state = state.clone();
                let inner = inner.clone();
                async move {
                    let location = location?;
                    if state.fail_marks.load(Ordering::SeqCst)
                        && location.as_ref().contains("/gc/marks/")
                    {
                        return Err(object_store::Error::Generic {
                            store: "fault",
                            source: "injected mark delete failure".into(),
                        });
                    }
                    let planted = state.lease_on_delete.lock().unwrap().take();
                    if let Some((path, body)) = planted {
                        inner.put(&path, PutPayload::from(body)).await?;
                    }
                    let n = state.deletes.fetch_add(1, Ordering::SeqCst);
                    if n >= state.fail_after.load(Ordering::SeqCst) {
                        return Err(object_store::Error::Generic {
                            store: "fault",
                            source: "injected delete failure".into(),
                        });
                    }
                    inner.delete(&location).await?;
                    Ok(location)
                }
            })
            .boxed()
    }
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// Deletes that fail after `k` objects stop the pass with an error and keep
/// the mark; the next pass completes, deletes each path once, and drops the
/// mark. A crash right after the mark was written is the same as a pass
/// that only marked.
#[tokio::test]
async fn failed_deletes_resume_on_the_next_pass() {
    let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-resume");
    let (_session, history) = build(&inner, &paths, 6).await;
    let faulty = FaultStore::new(inner.clone());
    let store: Arc<dyn ObjectStore> = faulty.clone();
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let t0 = Utc::now();
    // "Crash after the mark": this pass only marks.
    let marked = sweep_orphans_with(&ms, thin_options(t0, true, 50_000))
        .await
        .unwrap();
    assert!(marked.thin_marked > 20, "{marked:?}");
    assert_eq!(marks(&inner, &paths).await.len(), 1);
    let later = t0 + chrono::Duration::minutes(61);
    faulty.state.deletes.store(0, Ordering::SeqCst);
    faulty.state.fail_after.store(7, Ordering::SeqCst);
    let failed = sweep_orphans_with(&ms, thin_options(later, true, 50_000)).await;
    assert!(failed.is_err(), "{failed:?}");
    assert_eq!(marks(&inner, &paths).await.len(), 1, "the mark must stay");
    faulty.state.fail_after.store(usize::MAX, Ordering::SeqCst);
    let resumed = sweep_orphans_with(&ms, thin_options(later, true, 50_000))
        .await
        .unwrap();
    assert!(marks(&inner, &paths).await.is_empty(), "{resumed:?}");
    // Everything marked is gone, and nothing else.
    let again = sweep_orphans_with(&ms, thin_options(later, false, 50_000))
        .await
        .unwrap();
    assert_eq!(again.thin_candidates, 0, "{again:?}");
    for (version, expected) in history.iter().step_by(3) {
        let (state, _) = restored(&inner, &paths, *version).await.unwrap();
        assert_eq!(&state, expected, "v{version}");
    }
}

/// Crash at every step of a pass, on a fresh store each time: before the
/// mark (nothing written), after the mark, after `k` of its deletions for
/// `k` from the first to the last, and after every deletion but before the
/// mark itself was deleted. Each resumed pass ends with no mark, every
/// candidate deleted exactly once, nothing else deleted, and every restore
/// point exact.
#[tokio::test]
async fn a_crash_at_every_step_resumes_exactly() {
    // `Some(f)`: fail after `f(candidates)` deletions; `None`: fail the
    // mark's own deletion.
    type Step = Option<fn(usize) -> usize>;
    let steps: [Step; 5] = [
        None,
        Some(|_| 0),
        Some(|_| 1),
        Some(|n| n / 2),
        Some(|n| n - 1),
    ];
    for (i, step) in steps.into_iter().enumerate() {
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths(&format!("thin-crash-{i}"));
        let (_session, history) = build(&inner, &paths, 4).await;
        let faulty = FaultStore::new(inner.clone());
        let store: Arc<dyn ObjectStore> = faulty.clone();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let t0 = Utc::now();
        // "Crash before the mark": a dry run writes nothing.
        let before = sweep_orphans_with(&ms, thin_options(t0, false, 50_000))
            .await
            .unwrap();
        assert!(marks(&inner, &paths).await.is_empty());
        let candidates = before.thin_candidates;
        let listed = sst_objects(&inner, &paths).await;
        sweep_orphans_with(&ms, thin_options(t0, true, 50_000))
            .await
            .unwrap();
        assert_eq!(marks(&inner, &paths).await.len(), 1, "step {step:?}");
        let later = t0 + chrono::Duration::minutes(61);
        let step = step.map(|f| f(candidates));
        assert!(candidates > 10, "{before:?}");
        match step {
            Some(k) => {
                faulty.state.deletes.store(0, Ordering::SeqCst);
                faulty.state.fail_after.store(k, Ordering::SeqCst);
                let failed = sweep_orphans_with(&ms, thin_options(later, true, 50_000)).await;
                assert!(failed.is_err(), "step {k}: {failed:?}");
                faulty.state.fail_after.store(usize::MAX, Ordering::SeqCst);
            }
            None => {
                faulty.state.fail_marks.store(true, Ordering::SeqCst);
                let failed = sweep_orphans_with(&ms, thin_options(later, true, 50_000)).await;
                assert!(failed.is_err(), "mark delete: {failed:?}");
                faulty.state.fail_marks.store(false, Ordering::SeqCst);
                assert_eq!(
                    listed.len() - sst_objects(&inner, &paths).await.len(),
                    candidates,
                    "every path went before the mark"
                );
            }
        }
        assert_eq!(
            marks(&inner, &paths).await.len(),
            1,
            "step {step:?}: the mark stays"
        );
        faulty.state.deletes.store(0, Ordering::SeqCst);
        let resumed = sweep_orphans_with(&ms, thin_options(later, true, 50_000))
            .await
            .unwrap();
        assert!(
            marks(&inner, &paths).await.is_empty(),
            "step {step:?}: {resumed:?}"
        );
        let after = sst_objects(&inner, &paths).await;
        assert_eq!(listed.len() - after.len(), candidates, "step {step:?}");
        for path in after.keys() {
            assert!(listed.contains_key(path));
        }
        let again = sweep_orphans_with(&ms, thin_options(later, false, 50_000))
            .await
            .unwrap();
        assert_eq!(again.thin_candidates, 0, "step {step:?}: {again:?}");
        for (version, expected) in &history {
            let (state, _) = restored(&inner, &paths, *version).await.unwrap();
            assert_eq!(&state, expected, "step {step:?}: v{version}");
        }
    }
}

/// A lease that lands while the thinning pass deletes stops it at the next
/// re-check; the next pass keeps what the lease holds.
#[tokio::test]
async fn a_lease_during_thinning_deletes_stops_the_pass() {
    let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-midpass-lease");
    let (_session, history) = build(&inner, &paths, 6).await;
    let faulty = FaultStore::new(inner.clone());
    let store: Arc<dyn ObjectStore> = faulty.clone();
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let t0 = Utc::now();
    let marked = sweep_orphans_with(&ms, thin_options(t0, true, 50_000))
        .await
        .unwrap();
    assert!(marked.thin_marked > 4);
    let v = history[3].0;
    let lease = PinLease {
        version: v,
        expires_at_unix: Utc::now().timestamp() + 10 * 86_400,
        scope: PinScope::Point,
    };
    *faulty.state.lease_on_delete.lock().unwrap() = Some((
        paths.pin_object("clone-midpass"),
        Bytes::from(serde_json::to_vec(&lease).unwrap()),
    ));
    let options = SweepOptions {
        pin_recheck_every: 2,
        ..thin_options(t0 + chrono::Duration::minutes(61), true, 50_000)
    };
    let before = sst_objects(&inner, &paths).await;
    let stopped = sweep_orphans_with(&ms, options).await.unwrap();
    assert!(stopped.aborted_by_pin, "{stopped:?}");
    // At most the deletions before the re-check ran: the residual window a
    // copy's tolerant accelerator read covers.
    assert!(stopped.thin_deleted <= 2, "{stopped:?}");
    assert_eq!(marks(&inner, &paths).await.len(), 1, "the mark must stay");
    let stopped_at = sst_objects(&inner, &paths).await;
    assert_eq!(before.len() - stopped_at.len(), stopped.thin_deleted);
    let held: Vec<String> = referenced(&ms, [v])
        .await
        .into_keys()
        .filter(|p| stopped_at.contains_key(p))
        .collect();
    assert!(!held.is_empty());
    let next = sweep_orphans_with(&ms, options).await.unwrap();
    assert!(!next.aborted_by_pin, "{next:?}");
    assert!(next.thin_skipped_live > 0, "{next:?}");
    let after = sst_objects(&inner, &paths).await;
    for path in &held {
        assert!(
            after.contains_key(path),
            "{path} of the leased version was deleted"
        );
    }
    // The copy that took the lease is exact either way.
    let (state, _) = restored(&inner, &paths, v).await.unwrap();
    assert_eq!(state, history[3].1);
}

/// A mark that does not decode is kept and ignored; a second pass inside
/// the grace writes no second mark for the same paths; the cap spreads the
/// deletes over passes.
#[tokio::test]
async fn corrupt_marks_dedup_and_the_cap() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-marks");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let (_session, _history) = build(&store, &paths, 6).await;
    let corrupt = paths.gc_mark("0000000000000000-0000000000000000-0000.json");
    store
        .put(&corrupt, PutPayload::from_static(b"{not json"))
        .await
        .unwrap();
    let foreign = paths.gc_mark("0000000000000000-0000000000000001-0000.json");
    let other_rule = ThinMark {
        rule: "some-future-rule".into(),
        window_version: 0,
        horizon: 0,
        created_unix: 0,
        paths: vec!["sst/level0/whatever.nloc2".into()],
    };
    store
        .put(
            &foreign,
            PutPayload::from(serde_json::to_vec(&other_rule).unwrap()),
        )
        .await
        .unwrap();
    let t0 = Utc::now();
    let cap = 5;
    let first = sweep_orphans_with(&ms, thin_options(t0, true, cap))
        .await
        .unwrap();
    assert_eq!(first.thin_marks_corrupt, 2, "{first:?}");
    let n = first.thin_marked;
    assert!(n > 2 * cap, "{first:?}");
    // One mark object per `cap` paths.
    assert_eq!(marks(&store, &paths).await.len(), 2 + n.div_ceil(cap));
    let second = sweep_orphans_with(
        &ms,
        thin_options(t0 + chrono::Duration::minutes(10), true, cap),
    )
    .await
    .unwrap();
    assert_eq!(second.thin_marked, 0, "{second:?}");
    assert_eq!(marks(&store, &paths).await.len(), 2 + n.div_ceil(cap));
    let mut deleted = 0;
    let mut passes = 0;
    while deleted < n {
        let report = sweep_orphans_with(
            &ms,
            thin_options(t0 + chrono::Duration::minutes(61), true, cap),
        )
        .await
        .unwrap();
        assert!(report.thin_deleted <= cap, "{report:?}");
        assert!(report.thin_deleted > 0, "{report:?}");
        deleted += report.thin_deleted;
        passes += 1;
        assert!(passes <= n.div_ceil(cap), "too many passes");
    }
    assert_eq!(deleted, n);
    let left = marks(&store, &paths).await;
    assert_eq!(left.len(), 2, "only the two foreign marks stay: {left:?}");
    assert!(store.head(&corrupt).await.is_ok());
    assert!(store.head(&foreign).await.is_ok());
}

/// The dry run's prediction equals an independent offline classification of
/// the store (its listing plus the manifests, by the plan's rule), and the
/// real passes then delete exactly what the dry run predicted.
#[tokio::test]
async fn the_dry_run_equals_an_offline_classification() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-dryrun");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let (_session, _history) = build(&store, &paths, 6).await;
    // Settle the ordinary sweep first so the listing holds only what the
    // window keeps.
    let now = Utc::now();
    sweep_orphans_with(
        &ms,
        SweepOptions {
            now: Some(now),
            ..SweepOptions::new(u64::MAX, Duration::ZERO, 4, true)
        },
    )
    .await
    .unwrap();
    let dry = sweep_orphans_with(&ms, thin_options(now, false, 50_000))
        .await
        .unwrap();

    // Offline: list `sst/`, read the window lease and the current manifest,
    // and apply the rule as written in the plan.
    let prefix = format!("{}/", paths.namespace_prefix().as_ref());
    let listing: Vec<ObjectMeta> = store
        .list(Some(&Path::from(format!("{}sst", prefix))))
        .try_collect()
        .await
        .unwrap();
    let lease: PinLease = serde_json::from_slice(
        &store
            .get(&paths.pin_object("restore-points"))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap(),
    )
    .unwrap();
    let PinScope::Window { since } = lease.scope else {
        panic!("not a window lease")
    };
    let current = ms.load_current().await.unwrap().manifest;
    let live: std::collections::HashSet<String> = referenced(&ms, [current.version])
        .await
        .into_keys()
        .collect();
    let names: std::collections::HashSet<(String, String)> = listing
        .iter()
        .map(|m| {
            let rel = m.location.as_ref().strip_prefix(&prefix).unwrap();
            let (dir, file) = rel.rsplit_once('/').unwrap();
            (dir.to_owned(), file.to_owned())
        })
        .collect();
    let offline = |file: &str, dir: &str| -> bool {
        if file.ends_with(".nloc2")
            || file.ends_with(".nloc")
            || file.ends_with(".npp")
            || file.ends_with(".epidx")
        {
            return true;
        }
        if file.ends_with(".labelidx.pidx") || file.contains(".eqtix_") || file.contains(".rixidx_")
        {
            return false;
        }
        match file.strip_suffix(".pidx") {
            Some(stem) if stem.contains(".eqidx_") || stem.contains(".idx_") => {
                names.contains(&(dir.to_owned(), format!("{stem}.bin")))
            }
            _ => false,
        }
    };
    let (mut objects, mut bytes) = (0usize, 0u64);
    for meta in &listing {
        let rel = meta.location.as_ref().strip_prefix(&prefix).unwrap();
        let (dir, file) = rel.rsplit_once('/').unwrap();
        if offline(file, dir) && !live.contains(rel) && meta.last_modified >= since {
            objects += 1;
            bytes += meta.size;
        }
    }
    assert!(objects > 0);
    assert_eq!(
        (dry.thin_candidates, dry.thin_candidate_bytes),
        (objects, bytes),
        "{dry:?}"
    );
    assert_eq!(dry.thin_marked, objects);

    let t0 = Utc::now();
    sweep_orphans_with(&ms, thin_options(t0, true, 50_000))
        .await
        .unwrap();
    let real = sweep_orphans_with(
        &ms,
        thin_options(t0 + chrono::Duration::minutes(61), true, 50_000),
    )
    .await
    .unwrap();
    assert_eq!(
        (real.thin_deleted, real.thin_bytes_deleted),
        (objects, bytes),
        "{real:?}"
    );
    // The dry run's class rows, past the grace, match the real pass's.
    let thinned = real
        .classes
        .iter()
        .find(|c| c.reason == "thinned")
        .expect("a thinned row");
    assert_eq!((thinned.objects as usize, thinned.bytes), (objects, bytes));
}

/// Synthetic listing with the critics' adversarial names: only the exact
/// accelerator layouts are thinned.
#[tokio::test]
async fn adversarial_names_in_a_synthetic_listing() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-names");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let mut session = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();
    session.upsert_node("Person", id(1), &person(1, 0)).unwrap();
    commit(&mut session).await;
    refresh_restore_point_lease_at(&ms, 7 * 24 * HOUR, HOUR, Utc::now())
        .await
        .unwrap();
    let a = "0123456789abcdef0123456789abcdef";
    let b = "fedcba9876543210fedcba9876543210";
    // (file, expected to be thinned)
    let files: Vec<(String, bool)> = vec![
        (format!("{a}-nodes.nloc2"), true),
        (format!("{a}-nodes.nloc"), true),
        (format!("{a}-nodes.npp"), true),
        (format!("{a}-edges-fwd-KNOWS.epidx"), true),
        (format!("{a}-nodes-Person.idx_uid.pidx"), true),
        (format!("{a}-nodes-Person.idx_uid.bin"), false),
        (format!("{a}-nodes-Person.eqidx_city.pidx"), true),
        (format!("{a}-nodes-Person.eqidx_city.bin"), false),
        // A lone paged index (legacy body opted out or over its cap): primary.
        (format!("{a}-nodes-Person.eqidx_age.pidx"), false),
        (format!("{a}-nodes-Person.idx_email.pidx"), false),
        // Composite and relationship indexes, the label index: primary.
        (format!("{a}-nodes-Person.eqtix_city+age.pidx"), false),
        (format!("{a}-edges-fwd-KNOWS.rixidx_w.pidx"), false),
        (format!("{a}-nodes.labelidx.pidx"), false),
        // A .bin that would make a composite look paged: still never.
        (format!("{a}-nodes-Person.eqtix_city+age.bin"), false),
        (format!("{a}-edges-fwd-KNOWS.rixidx_w.bin"), false),
        // Label / property names carrying a marker: ambiguous stems.
        (format!("{b}-nodes-a.idx_b.idx_c.pidx"), false),
        (format!("{b}-nodes-a.idx_b.idx_c.bin"), false),
        (format!("{b}-nodes-x.eqidx_y.idx_z.pidx"), false),
        (format!("{b}-nodes-x.eqidx_y.idx_z.bin"), false),
        (format!("{b}-nodes-L.rixidx_.idx_p.pidx"), false),
        (format!("{b}-nodes-L.rixidx_.idx_p.bin"), false),
        (format!("{b}-nodes-L.eqtix_q.eqidx_p.pidx"), false),
        (format!("{b}-nodes-L.eqtix_q.eqidx_p.bin"), false),
        // An edge type with a composite marker.
        (format!("{b}-edges-fwd-T.eqtix_x.epidx"), false),
        // Mandatory bodies whatever their label says.
        (format!("{b}-nodes-Person.nloc2.parquet"), false),
        (format!("{b}-edges-fwd-x.epidx.csr"), false),
        (format!("{b}-edges-fwd-x.epidx.ep.csr"), false),
        // Non-canonical ids or shapes.
        ("nodes.nloc2".to_string(), false),
        ("0123-nodes.nloc2".to_string(), false),
        (
            "0123456789ABCDEF0123456789ABCDEF-nodes.nloc2".to_string(),
            false,
        ),
        (format!("{a}nodes.nloc2"), false),
        (format!("{a}-nodes-Person.nloc2"), false),
        (format!("{a}-edges.epidx"), false),
        (format!("{a}-nodes-Person.idx_.pidx.bak"), false),
        (format!("{a}-nodes-Person.vg"), false),
        (format!("{a}-nodes-Person.ft4"), false),
        (format!("{a}-nodes-Person.slb"), false),
        (format!("{a}-nodes.bloom"), false),
    ];
    for (file, _) in &files {
        store
            .put(
                &paths.sst_object(1, file),
                PutPayload::from_static(b"synthetic"),
            )
            .await
            .unwrap();
    }
    // A sibling in ANOTHER level does not count.
    store
        .put(
            &paths.sst_object(2, &format!("{a}-nodes-Person.idx_email.bin")),
            PutPayload::from_static(b"synthetic"),
        )
        .await
        .unwrap();
    let report = sweep_orphans_with(&ms, thin_options(Utc::now(), false, 50_000))
        .await
        .unwrap();
    let expected = files.iter().filter(|(_, thin)| *thin).count();
    assert_eq!(report.thin_candidates, expected, "{report:?}");
    // And exactly those, by name.
    sweep_orphans_with(&ms, thin_options(Utc::now(), true, 50_000))
        .await
        .unwrap();
    let mark_paths: BTreeSet<String> = {
        let mut out = BTreeSet::new();
        for meta in marks(&store, &paths).await {
            let body = store
                .get(&meta.location)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            let mark: ThinMark = serde_json::from_slice(&body).unwrap();
            out.extend(mark.paths);
        }
        out
    };
    let want: BTreeSet<String> = files
        .iter()
        .filter(|(_, thin)| *thin)
        .map(|(f, _)| format!("sst/level1/{f}"))
        .collect();
    assert_eq!(mark_paths, want);
}

/// Load: 100 000 candidates in one namespace finish in two deleting passes
/// at the default cap of 50 000.
#[tokio::test]
async fn a_hundred_thousand_candidates_take_two_passes() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-load");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let mut session = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();
    session.upsert_node("Person", id(1), &person(1, 0)).unwrap();
    commit(&mut session).await;
    refresh_restore_point_lease_at(&ms, 7 * 24 * HOUR, HOUR, Utc::now())
        .await
        .unwrap();
    let body = Bytes::from_static(b"x");
    futures::stream::iter(0..100_000u32)
        .map(|i| {
            let store = store.clone();
            let path =
                paths.sst_object(1 + i % 3, &format!("{:032x}-nodes.npp", u128::from(i) + 1));
            let body = body.clone();
            async move { store.put(&path, PutPayload::from(body)).await.map(|_| ()) }
        })
        .buffer_unordered(64)
        .try_collect::<Vec<()>>()
        .await
        .unwrap();
    let t0 = Utc::now();
    let started = std::time::Instant::now();
    let marked = sweep_orphans_with(&ms, thin_options(t0, true, DEFAULT_MAX_THIN_DELETES))
        .await
        .unwrap();
    assert_eq!(marked.thin_marked, 100_000);
    assert_eq!(marks(&store, &paths).await.len(), 2);
    let later = t0 + chrono::Duration::minutes(61);
    let one = sweep_orphans_with(&ms, thin_options(later, true, DEFAULT_MAX_THIN_DELETES))
        .await
        .unwrap();
    let two = sweep_orphans_with(&ms, thin_options(later, true, DEFAULT_MAX_THIN_DELETES))
        .await
        .unwrap();
    assert_eq!((one.thin_deleted, two.thin_deleted), (50_000, 50_000));
    assert!(marks(&store, &paths).await.is_empty());
    eprintln!(
        "100k candidates: mark + 2 delete passes in {:?}",
        started.elapsed()
    );
}

/// A lagging follower holds a floor lease at its version: nothing it reads
/// is thinned. With its lease gone (read-only credentials) its version's
/// accelerators may be thinned, and its reads stay exact: a missing
/// accelerator falls back to the SST body.
#[tokio::test]
async fn a_lagging_follower_reads_exactly() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("thin-follower");
    let ms = ManifestStore::new(store.clone(), paths.clone());
    let (mut session, history) = build(&store, &paths, 4).await;
    let options = crate::follower::FollowerOptions {
        cache: None,
        read_caches: false,
        node_cache_bytes: 0,
        lease_ttl: 30 * 24 * HOUR,
        ..Default::default()
    };
    let follower = crate::follower::Follower::open(store.clone(), paths.clone(), options)
        .await
        .unwrap();
    let pinned = follower.manifest_version();
    let expected = history
        .iter()
        .find(|(v, _)| *v == pinned)
        .unwrap()
        .1
        .clone();
    // The writer moves on: more rounds, flushes and compactions.
    for round in 10..14i64 {
        for n in 1..=PEOPLE {
            session
                .upsert_node("Person", id(n), &person(n, round))
                .unwrap();
        }
        commit(&mut session).await;
        let schema = session.snapshot().manifest().manifest.schema.clone();
        session.flush(schema.clone()).await.unwrap();
        session.compact_l0(&schema).await.unwrap();
    }
    let t0 = Utc::now();
    sweep_orphans_with(&ms, thin_options(t0, true, 50_000))
        .await
        .unwrap();
    let with_lease = sweep_orphans_with(
        &ms,
        thin_options(t0 + chrono::Duration::minutes(61), true, 50_000),
    )
    .await
    .unwrap();
    assert!(with_lease.thin_deleted > 0, "{with_lease:?}");
    let held: Vec<String> = referenced(&ms, [pinned]).await.into_keys().collect();
    let after = sst_objects(&store, &paths).await;
    for path in held.iter().filter(|p| p.starts_with("sst/")) {
        assert!(
            after.contains_key(path),
            "{path} of the follower's version was deleted"
        );
    }
    let snap = follower.snapshot().arc();
    assert_eq!(state_of(&snap.borrow()).await, expected);

    // The lease is gone (a follower without write access): its version's
    // accelerators are thinned, its answers do not change.
    let pins: Vec<ObjectMeta> = store
        .list(Some(&paths.pins_dir()))
        .try_collect()
        .await
        .unwrap();
    for meta in pins {
        let body = store
            .get(&meta.location)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        if let Ok(lease) = serde_json::from_slice::<PinLease>(&body) {
            if lease.scope == PinScope::Floor {
                store.delete(&meta.location).await.unwrap();
            }
        }
    }
    let t1 = Utc::now() + chrono::Duration::minutes(62);
    sweep_orphans_with(&ms, thin_options(t1, true, 50_000))
        .await
        .unwrap();
    let without = sweep_orphans_with(
        &ms,
        thin_options(t1 + chrono::Duration::minutes(61), true, 50_000),
    )
    .await
    .unwrap();
    let after = sst_objects(&store, &paths).await;
    let lost = held
        .iter()
        .filter(|p| p.starts_with("sst/") && !after.contains_key(*p))
        .count();
    assert!(
        lost > 0,
        "nothing of the follower's version was thinned: {without:?}"
    );
    assert_eq!(state_of(&snap.borrow()).await, expected);
}

/// Live harness, not part of the suite: one sweep pass with thinning over a
/// namespace in a real object store, as a writer would run it.
///
/// - `NAMIDB_S5_URI`: the namespace (`s3://bucket?endpoint=…&ns=<ns>`);
/// - `NAMIDB_S5_MODE`: `dry` (report only), `real` (marks and deletes);
/// - `NAMIDB_S5_NOW_OFFSET_SECS`: the pass's clock relative to the host's;
/// - `NAMIDB_S5_MIN_AGE_SECS`: `min_age` (default 86 400).
///
/// Prints the report as one JSON line prefixed `S5REPORT `, with the pass's
/// wall time in milliseconds.
#[tokio::test]
#[ignore = "live harness: needs NAMIDB_S5_URI"]
async fn s5_live_harness() {
    let uri = std::env::var("NAMIDB_S5_URI").expect("NAMIDB_S5_URI");
    let (store, paths) = crate::parse_uri(&uri).expect("uri");
    let ms = ManifestStore::new(store, paths);
    let real = std::env::var("NAMIDB_S5_MODE").as_deref() == Ok("real");
    let offset: i64 = std::env::var("NAMIDB_S5_NOW_OFFSET_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let min_age: u64 = std::env::var("NAMIDB_S5_MIN_AGE_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(86_400);
    let options = SweepOptions {
        now: Some(Utc::now() + chrono::Duration::seconds(offset)),
        min_age: Duration::from_secs(min_age),
        superseded_min_age: Duration::from_secs(min_age).min(DEFAULT_SUPERSEDED_MIN_AGE),
        thin: Some(ThinOptions::default()),
        ..SweepOptions::new(u64::MAX, Duration::from_secs(min_age), 4, real)
    };
    let started = std::time::Instant::now();
    let report = sweep_orphans_with(&ms, options).await.expect("sweep");
    let mut value = serde_json::to_value(&report).unwrap();
    value["wall_ms"] = serde_json::json!(started.elapsed().as_millis() as u64);
    println!("S5REPORT {value}");
}

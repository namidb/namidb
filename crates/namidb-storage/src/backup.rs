//! Consistent namespace snapshot copy: backup and restore.
//!
//! A namespace's durable state at a manifest version is the manifest body for
//! that version plus every object it references: the SST bodies and their
//! bloom / unique / equality / label-index side-cars, and the WAL segments
//! still needed for recovery. Every one of those objects is immutable once
//! written (compaction and flush only ever add new objects; the orphan sweep
//! only deletes ones no retained manifest references). So copying the set a
//! pinned manifest names is **consistent by construction**: the pinned version
//! can neither gain nor lose a referenced object while the copy runs.
//!
//! [`copy_namespace_snapshot`] is the one primitive behind both directions.
//! Backup copies a live namespace into a fresh location; restore copies a
//! backup back over a target. They are the same operation — pin a version,
//! copy its closure, write the pointer last — so they share an implementation.
//!
//! The destination is left as a self-contained namespace renumbered to
//! version 0 (a fresh epoch), exactly as a freshly bootstrapped namespace that
//! then ingested the data would look. That keeps the restored namespace from
//! carrying dangling references to manifest versions that were never copied,
//! which the orphan sweep's retention horizon would otherwise try to load.
//!
//! While the copy runs it holds a **retention pin lease** on the source
//! (`manifest/pins/<uuid>.json`, [`crate::pin`], scoped to the one version
//! it copies): the orphan sweep keeps every unexpired lease's closure, so a
//! concurrent compaction plus sweep cannot delete the pinned closure
//! mid-copy. The lease is renewed as
//! the copy progresses and released when it finishes (or errors); a crashed
//! copy leaks a lease that simply expires. Residual window: a sweep already
//! past its own pin listing when the lease lands can still reclaim a version
//! *older than every in-process reader*; the copy then fails loudly with
//! `NotFound` rather than producing a truncated snapshot — retry it.

use std::sync::Arc;

use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload, WriteMultipart};
use tracing::debug;

use crate::error::{Error, Result};
use crate::fence::Epoch;
use crate::manifest::{Manifest, ManifestPointer, ManifestStore};
use crate::paths::NamespacePaths;
use crate::pin::{PinScope, RetentionPin, DEFAULT_PIN_TTL};

/// Outcome of a completed [`copy_namespace_snapshot`].
#[derive(Debug, Clone)]
pub struct SnapshotCopyReport {
    /// The source manifest version that was copied (before renumbering).
    pub source_version: u64,
    /// When that version was committed (its manifest's `created_at`): the
    /// instant the copy is a snapshot of.
    pub source_created_at: chrono::DateTime<chrono::Utc>,
    /// Objects written to the destination, including the manifest body and
    /// the pointer.
    pub objects_copied: usize,
    /// Total bytes read from the source and written to the destination.
    pub bytes_copied: u64,
}

/// Copy a consistent snapshot of the namespace at `(src_store, src_paths)`
/// into `(dst_store, dst_paths)`, pinned to manifest `version` (or the current
/// committed version when `None`).
///
/// The destination is left openable: its pointer is written **last**, so an
/// interrupted copy leaves an un-pointed set of objects rather than a
/// half-written namespace. Its `v0.json` is written only after every object
/// it references, so if the copy got that far, opening the destination
/// adopts the complete snapshot (see [`ManifestStore::bootstrap`]); a retry
/// should clear the leftovers first ([`delete_namespace_objects`]), since
/// the stray `v0.json` collides with its Create. The snapshot
/// is renumbered to version 0 with a fresh epoch, so the destination is a
/// self-contained namespace.
///
/// `overwrite` guards the destination: `false` (the default for a backup)
/// refuses when the destination already holds a `current.json`, so a backup
/// can never clobber a live namespace; `true` (a restore over a corrupted or
/// stale namespace) proceeds. The guard is a best-effort `head` check, not a
/// lock: a restore must run against an offline destination, since there is no
/// fencing against a concurrent writer (or a concurrent restore) here. When
/// `overwrite` replaces a populated destination, objects the prior namespace
/// owned (its SST bodies and older manifest versions) are left as orphans the
/// new manifest does not reference; prefer restoring into a fresh location, or
/// run the orphan sweep afterwards to reclaim the space.
///
/// The copy holds a retention pin lease on the source for its whole duration
/// (see the module docs), so it is safe against a concurrent compaction plus
/// orphan sweep — the janitor keeps the pinned closure alive until the lease
/// is released or expires. Restore reads from a backup destination, where no
/// janitor runs; the lease it writes there is inert and removed on completion.
pub async fn copy_namespace_snapshot(
    src_store: Arc<dyn ObjectStore>,
    src_paths: NamespacePaths,
    dst_store: Arc<dyn ObjectStore>,
    dst_paths: NamespacePaths,
    version: Option<u64>,
    overwrite: bool,
    verify: bool,
) -> Result<SnapshotCopyReport> {
    copy_namespace_snapshot_resumable(
        src_store, src_paths, dst_store, dst_paths, version, overwrite, verify, false,
    )
    .await
}

/// [`copy_namespace_snapshot`] that, with `resume`, keeps destination objects
/// a previous attempt of the same copy already wrote (same path and size;
/// snapshot objects are immutable and uniquely named). Meant for retrying a
/// backup into its own destination; a restore over a damaged namespace should
/// not resume, since it must replace whatever is there.
#[allow(clippy::too_many_arguments)]
pub async fn copy_namespace_snapshot_resumable(
    src_store: Arc<dyn ObjectStore>,
    src_paths: NamespacePaths,
    dst_store: Arc<dyn ObjectStore>,
    dst_paths: NamespacePaths,
    version: Option<u64>,
    overwrite: bool,
    verify: bool,
    resume: bool,
) -> Result<SnapshotCopyReport> {
    // Refuse to stomp a live destination (one with a manifest pointer, see
    // [`has_manifest_pointer`]) unless explicitly told to.
    if !overwrite && has_manifest_pointer(&dst_store, &dst_paths).await? {
        return Err(Error::precondition(format!(
            "destination namespace '{}' already has a manifest pointer — pass overwrite/--force to replace it",
            dst_paths.namespace()
        )));
    }

    // Pin the manifest version to copy.
    let src_manifests = ManifestStore::new(src_store.clone(), src_paths.clone());
    let manifest: Manifest = match version {
        Some(v) => src_manifests.load_manifest_at(v).await?,
        None => Arc::unwrap_or_clone(src_manifests.load_current().await?.manifest),
    };
    let source_version = manifest.version;

    // Make the pin durable: a lease object the source's orphan sweep honours,
    // so the pinned closure stays alive across processes while the copy runs.
    // A point lease: the copy reads this version's closure and nothing newer,
    // so pinning an old restore point does not make every sweep load every
    // manifest between it and current (a floor would).
    let mut pin = RetentionPin::acquire_scoped(
        src_store.clone(),
        &src_paths,
        source_version,
        PinScope::Point,
        DEFAULT_PIN_TTL,
    )
    .await?;
    // Close the load-then-pin race: a sweep could have reclaimed the pinned
    // version between our load and the lease becoming visible. Once the body
    // is confirmed present *after* the lease exists, every later sweep (which
    // lists pins before deleting) retains the whole closure.
    if let Err(e) = src_store
        .head(&src_paths.manifest_version(source_version))
        .await
    {
        let _ = pin.release().await;
        return Err(Error::precondition(format!(
            "source manifest version {source_version} was reclaimed while the retention pin was \
             being acquired — retry the copy: {e}"
        )));
    }

    let result = copy_snapshot_pinned(
        &src_store, &src_paths, &dst_store, &dst_paths, manifest, overwrite, verify, resume,
        &mut pin,
    )
    .await;
    if let Err(e) = pin.release().await {
        // Benign: the lease expires on its own; the next sweep reclaims it.
        debug!(error = %e, "failed to release the backup retention pin");
    }
    result
}

/// Whether the namespace at `(store, paths)` has a manifest pointer, i.e.
/// exists: the Create-only family (`manifest/pointer/p<N>.json`, RFC-029) for
/// current namespaces, or the legacy `manifest/current.json` for ones
/// bootstrapped before it. A best-effort probe, not a lock.
pub async fn has_manifest_pointer(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
) -> Result<bool> {
    let has_family = {
        let mut s = store.list(Some(&paths.pointer_dir()));
        s.try_next().await.map_err(Error::ObjectStore)?.is_some()
    };
    if has_family {
        return Ok(true);
    }
    // Only a definite NotFound means "no legacy pointer": a throttled or
    // failed HEAD must not read as absence, since callers wipe a target they
    // believe was never opened.
    match store.head(&paths.current_pointer()).await {
        Ok(_) => Ok(true),
        Err(object_store::Error::NotFound { .. }) => Ok(false),
        Err(e) => Err(Error::ObjectStore(e)),
    }
}

/// Delete every object under the namespace prefix at `(store, paths)` and
/// return how many were removed. The manifest pointers (the pointer family
/// and the legacy `current.json`) go first and the manifest bodies next, so a
/// run that stops partway leaves neither a pointer nor a `v0` body that a
/// later bootstrap could adopt over objects that are already gone.
///
/// Only for a namespace nothing holds open: there is no fencing here. The
/// multi-tenant admin restore uses it, under its registry reservation, to
/// clear the leftovers of an interrupted or failed copy into a target that
/// has no pointer.
pub async fn delete_namespace_objects(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
) -> Result<usize> {
    let pointer_dir = paths.pointer_dir();
    let current = paths.current_pointer();
    let manifest_dir = paths.manifest_dir();
    let mut pointers = Vec::new();
    let mut manifests = Vec::new();
    let mut rest = Vec::new();
    let mut listing = store.list(Some(&paths.namespace_prefix()));
    while let Some(meta) = listing.try_next().await.map_err(Error::ObjectStore)? {
        if meta.location == current || meta.location.prefix_matches(&pointer_dir) {
            pointers.push(meta.location);
        } else if meta.location.prefix_matches(&manifest_dir) {
            manifests.push(meta.location);
        } else {
            rest.push(meta.location);
        }
    }
    let mut deleted = 0usize;
    for location in pointers.into_iter().chain(manifests) {
        match store.delete(&location).await {
            Ok(()) => deleted += 1,
            Err(object_store::Error::NotFound { .. }) => {}
            Err(e) => return Err(Error::ObjectStore(e)),
        }
    }
    let mut results = store.delete_stream(futures::stream::iter(rest.into_iter().map(Ok)).boxed());
    while let Some(result) = results.next().await {
        match result {
            Ok(_) => deleted += 1,
            Err(object_store::Error::NotFound { .. }) => {}
            Err(e) => return Err(Error::ObjectStore(e)),
        }
    }
    Ok(deleted)
}

/// The copy body, run while `pin` holds the source's retention horizon. The
/// lease is renewed as objects are copied (a cheap elapsed-time check per
/// object) so a long copy — or one large object streaming for a while —
/// cannot outlive it.
#[allow(clippy::too_many_arguments)]
async fn copy_snapshot_pinned(
    src_store: &Arc<dyn ObjectStore>,
    src_paths: &NamespacePaths,
    dst_store: &Arc<dyn ObjectStore>,
    dst_paths: &NamespacePaths,
    mut manifest: Manifest,
    overwrite: bool,
    verify: bool,
    resume: bool,
    pin: &mut RetentionPin,
) -> Result<SnapshotCopyReport> {
    let source_version = manifest.version;
    let source_created_at = manifest.created_at;
    let mut objects_copied = 0usize;
    let mut bytes_copied = 0u64;

    let src_prefix = src_paths.namespace_prefix();
    let dst_prefix = dst_paths.namespace_prefix();

    // We copy exactly the manifest's referenced closure and nothing else. In
    // particular `memtable_snapshot.bin` is deliberately skipped: it is not
    // manifest-referenced and reflects the live memtable, so a stale copy would
    // make recovery skip WAL records past its floor (silent data loss). The
    // restored namespace simply writes a fresh one on its next flush.

    // 1. SST bodies and their side-cars, addressed by their relative path
    //    (`<prefix>/<relative>`), which is identical at source and destination.
    for sst in &mut manifest.ssts {
        // Authoritative bodies and legacy sidecars are mandatory. Optional
        // range-readable accelerators are copied separately below so a
        // downgrade-era janitor that swept fields it did not understand does
        // not make an otherwise exact snapshot unrestorable.
        let mut rels: Vec<String> = vec![sst.path.clone()];
        if let Some(b) = &sst.bloom {
            rels.push(b.path.clone());
        }
        for u in &sst.unique_property_indices {
            rels.push(u.path.clone());
        }
        for e in &sst.equality_property_indices {
            rels.push(e.path.clone());
        }
        for c in &sst.composite_equality_indices {
            rels.push(c.path.clone());
        }
        if let Some(l) = &sst.label_index {
            rels.push(l.path.clone());
        }
        for rel in rels {
            let from = Path::from(format!("{}/{}", src_prefix.as_ref(), rel));
            let to = Path::from(format!("{}/{}", dst_prefix.as_ref(), rel));
            bytes_copied += copy_object(src_store, dst_store, &from, &to, resume).await?;
            objects_copied += 1;
            pin.renew_if_due().await?;
        }

        for unique in &mut sst.unique_property_indices {
            let Some(paged) = unique.paged.clone() else {
                continue;
            };
            match copy_optional_accelerator(
                src_store,
                dst_store,
                &src_prefix,
                &dst_prefix,
                &paged.path,
                resume,
            )
            .await?
            {
                Some(size) => {
                    bytes_copied += size;
                    objects_copied += 1;
                }
                None => unique.paged = None,
            }
            pin.renew_if_due().await?;
        }
        for equality in &mut sst.equality_property_indices {
            let Some(paged) = equality.paged.clone() else {
                continue;
            };
            match copy_optional_accelerator(
                src_store,
                dst_store,
                &src_prefix,
                &dst_prefix,
                &paged.path,
                resume,
            )
            .await?
            {
                Some(size) => {
                    bytes_copied += size;
                    objects_copied += 1;
                }
                None => equality.paged = None,
            }
            pin.renew_if_due().await?;
        }
        for composite in &mut sst.composite_equality_indices {
            let Some(paged) = composite.paged.clone() else {
                continue;
            };
            match copy_optional_accelerator(
                src_store,
                dst_store,
                &src_prefix,
                &dst_prefix,
                &paged.path,
                resume,
            )
            .await?
            {
                Some(size) => {
                    bytes_copied += size;
                    objects_copied += 1;
                }
                None => composite.paged = None,
            }
            pin.renew_if_due().await?;
        }
        if let Some(point) = crate::manifest::edge_point_sidecar_path(sst) {
            if let Some(size) = copy_optional_accelerator(
                src_store,
                dst_store,
                &src_prefix,
                &dst_prefix,
                &point,
                resume,
            )
            .await?
            {
                bytes_copied += size;
                objects_copied += 1;
            }
            pin.renew_if_due().await?;
        }
        if let Some(locator) = sst.node_locator.clone() {
            match copy_optional_accelerator(
                src_store,
                dst_store,
                &src_prefix,
                &dst_prefix,
                &locator.path,
                resume,
            )
            .await?
            {
                Some(size) => {
                    bytes_copied += size;
                    objects_copied += 1;
                }
                None => sst.node_locator = None,
            }
            pin.renew_if_due().await?;
            if let Some(properties) = locator.property_pages {
                if sst.node_locator.is_some() {
                    match copy_optional_accelerator(
                        src_store,
                        dst_store,
                        &src_prefix,
                        &dst_prefix,
                        &properties.path,
                        resume,
                    )
                    .await?
                    {
                        Some(size) => {
                            bytes_copied += size;
                            objects_copied += 1;
                        }
                        None => {
                            if let Some(locator) = &mut sst.node_locator {
                                locator.property_pages = None;
                            }
                        }
                    }
                    pin.renew_if_due().await?;
                }
            }
        }
    }

    // 2. WAL segments still needed for recovery, addressed by seq (the same
    //    canonical key the recovery path reads them back through).
    for seg in &manifest.wal_segments {
        let from = src_paths.wal_segment(seg.seq);
        let to = dst_paths.wal_segment(seg.seq);
        bytes_copied += copy_object(src_store, dst_store, &from, &to, resume).await?;
        objects_copied += 1;
        pin.renew_if_due().await?;
    }

    // 3. The manifest body, renumbered to a self-contained version 0 / fresh
    //    epoch. Its SST paths are relative, so it transplants unchanged apart
    //    from the version and epoch fields. When NOT overwriting, publish via
    //    `PutMode::Create` (If-None-Match:*) so a concurrent backup that raced
    //    past the pre-check is caught at the linearization point instead of
    //    silently stomping (closing the head()-pre-check TOCTOU).
    manifest.version = 0;
    manifest.epoch = Epoch::ZERO;
    let manifest_path = dst_paths.manifest_version(0);
    let manifest_bytes = serde_json::to_vec(&manifest)?;
    bytes_copied += manifest_bytes.len() as u64;
    let publish_create = !overwrite;
    dst_store
        .put_opts(
            &manifest_path,
            PutPayload::from(manifest_bytes),
            PutOptions::from(if publish_create {
                PutMode::Create
            } else {
                PutMode::Overwrite
            }),
        )
        .await
        .map_err(|e| match e {
            object_store::Error::AlreadyExists { .. } => Error::precondition(format!(
                "destination namespace '{}' was written concurrently — retry or pass overwrite/--force",
                dst_paths.namespace()
            )),
            other => Error::ObjectStore(other),
        })?;
    objects_copied += 1;

    // 4. The pointer LAST, so the destination commits atomically from a
    //    reader's view. Its `manifest_path` is absolute, so it is rebased onto
    //    the destination's own key. RFC-029: written into the Create-only
    //    family as `pointer/p0.json`. On an `overwrite` restore, clear any
    //    existing family first so the renumbered version-0 pointer is the
    //    authoritative maximum (a leftover higher `p<N>` would otherwise shadow
    //    the restore). Also delete the legacy `current.json` if present to avoid
    //    leaving a stale pointer that would shadow the new family.
    if overwrite {
        let mut leftovers = Vec::new();
        let mut s = dst_store.list(Some(&dst_paths.pointer_dir()));
        while let Some(meta) = s.try_next().await.map_err(Error::ObjectStore)? {
            leftovers.push(meta.location);
        }
        for loc in leftovers {
            dst_store.delete(&loc).await.map_err(Error::ObjectStore)?;
        }
        // Delete legacy current.json if present — it would shadow the new
        // pointer family on load (legacy fallback takes precedence when both exist).
        if dst_store.head(&dst_paths.current_pointer()).await.is_ok() {
            dst_store
                .delete(&dst_paths.current_pointer())
                .await
                .map_err(Error::ObjectStore)?;
        }
        // Delete leftover write-once manifest version bodies above the restored
        // v0. They would otherwise collide with the reopened writer's
        // PutMode::Create on v1..vN → ManifestCommitCas → the restored namespace
        // could never accept a write again (permanently bricked). Keep the v0
        // body we just published; skip the pointer/ subdir and current.json.
        let v0_str = dst_paths.manifest_version(0).as_ref().to_string();
        let mut stale_bodies = Vec::new();
        let mut ms = dst_store.list(Some(&dst_paths.manifest_dir()));
        while let Some(meta) = ms.try_next().await.map_err(Error::ObjectStore)? {
            let s = meta.location.as_ref();
            let is_version_body = !s.contains("/pointer/")
                && s.rsplit('/')
                    .next()
                    .map(|f| f.starts_with('v') && f.ends_with(".json"))
                    .unwrap_or(false);
            if is_version_body && s != v0_str {
                stale_bodies.push(meta.location);
            }
        }
        for loc in stale_bodies {
            dst_store.delete(&loc).await.map_err(Error::ObjectStore)?;
        }
        // Delete the destination's stale memtable snapshot: recovery trusts it
        // unconditionally, so leaving it would resurrect pre-restore rows and
        // drop the restored WAL tail.
        if dst_store.head(&dst_paths.memtable_snapshot()).await.is_ok() {
            dst_store
                .delete(&dst_paths.memtable_snapshot())
                .await
                .map_err(Error::ObjectStore)?;
        }
        // 3.6 gate (FMT-8): resumable index builds of the replaced lineage.
        // Their checkpoints name basis versions of the OLD manifest chain,
        // which the restored chain renumbers from v0; a resume could
        // otherwise install chunks built from the old data. Drop every
        // `build/` object and every `manifest/pins/build-*.json` lease.
        let mut stale_builds = Vec::new();
        let mut bs = dst_store.list(Some(&dst_paths.build_dir()));
        while let Some(meta) = bs.try_next().await.map_err(Error::ObjectStore)? {
            stale_builds.push(meta.location);
        }
        let mut ps = dst_store.list(Some(&dst_paths.pins_dir()));
        while let Some(meta) = ps.try_next().await.map_err(Error::ObjectStore)? {
            if meta
                .location
                .filename()
                .is_some_and(|name| name.starts_with(crate::paths::BUILD_PIN_PREFIX))
            {
                stale_builds.push(meta.location);
            }
        }
        for loc in stale_builds {
            match dst_store.delete(&loc).await {
                Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
                Err(e) => return Err(Error::ObjectStore(e)),
            }
        }
    }
    let pointer = ManifestPointer {
        version: 0,
        epoch: Epoch::ZERO,
        manifest_path: manifest_path.as_ref().to_string(),
    };
    let pointer_bytes = serde_json::to_vec(&pointer)?;
    bytes_copied += pointer_bytes.len() as u64;
    dst_store
        .put_opts(
            &dst_paths.pointer_version(0),
            PutPayload::from(pointer_bytes.clone()),
            PutOptions::from(if publish_create {
                PutMode::Create
            } else {
                PutMode::Overwrite
            }),
        )
        .await
        .map_err(|e| match e {
            object_store::Error::AlreadyExists { .. } => Error::precondition(format!(
                "destination namespace '{}' was written concurrently — retry or pass overwrite/--force",
                dst_paths.namespace()
            )),
            other => Error::ObjectStore(other),
        })?;
    objects_copied += 1;

    // Also publish the advisory `current.json` (see manifest.rs) so the
    // restored namespace is findable via a non-LIST read on EC stores.
    dst_store
        .put(
            &dst_paths.current_pointer(),
            PutPayload::from(pointer_bytes),
        )
        .await
        .map_err(Error::ObjectStore)?;
    objects_copied += 1;

    // Optional post-copy consistency verify: re-open the destination and HEAD
    // every manifest-referenced object to confirm it landed with a non-zero
    // size. Catches a partial copy (a dropped/short write) before the caller
    // trusts the snapshot.
    if verify {
        verify_snapshot(dst_store, dst_paths, &manifest).await?;
    }

    Ok(SnapshotCopyReport {
        source_version,
        source_created_at,
        objects_copied,
        bytes_copied,
    })
}

/// Re-open the destination and HEAD every SST body, side-car, and WAL segment
/// the (renumbered) manifest references, failing if any is missing or
/// empty. A best-effort integrity gate for `--verify`.
async fn verify_snapshot(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    manifest: &Manifest,
) -> Result<()> {
    let prefix = paths.namespace_prefix();
    for sst in &manifest.ssts {
        let rels: Vec<&str> = std::iter::once(sst.path.as_str())
            .chain(sst.bloom.as_ref().map(|b| b.path.as_str()))
            .chain(sst.unique_property_indices.iter().map(|u| u.path.as_str()))
            .chain(
                sst.unique_property_indices
                    .iter()
                    .filter_map(|u| u.paged.as_ref().map(|p| p.path.as_str())),
            )
            .chain(
                sst.equality_property_indices
                    .iter()
                    .map(|e| e.path.as_str()),
            )
            .chain(
                sst.equality_property_indices
                    .iter()
                    .filter_map(|e| e.paged.as_ref().map(|p| p.path.as_str())),
            )
            .chain(sst.label_index.as_ref().map(|l| l.path.as_str()))
            .chain(sst.node_locator.as_ref().map(|l| l.path.as_str()))
            .chain(
                sst.node_locator
                    .as_ref()
                    .and_then(|locator| locator.property_pages.as_ref())
                    .map(|properties| properties.path.as_str()),
            )
            .collect();
        for rel in rels {
            let p = Path::from(format!("{}/{}", prefix.as_ref(), rel));
            let meta = store.head(&p).await.map_err(|e| {
                Error::precondition(format!("verify: missing SST object {rel}: {e}"))
            })?;
            if meta.size == 0 {
                return Err(Error::precondition(format!(
                    "verify: SST object {rel} is empty (0 bytes)"
                )));
            }
        }
    }
    for seg in &manifest.wal_segments {
        let p = paths.wal_segment(seg.seq);
        let meta = store.head(&p).await.map_err(|e| {
            Error::precondition(format!("verify: missing WAL segment {}: {e}", seg.seq))
        })?;
        if meta.size == 0 {
            return Err(Error::precondition(format!(
                "verify: WAL segment {} is empty",
                seg.seq
            )));
        }
    }
    Ok(())
}

/// Part size for the copy path. Objects at or below one part are copied with
/// one GET and a plain buffered PUT (the common case: manifests, pointers,
/// small SSTs); larger ones are read as ranged GETs of this size and written
/// through a multipart upload in parts of this size. 8 MiB clears every cloud
/// store's minimum non-final part size (S3: 5 MiB) and, with 10k parts, bounds
/// a single object at 80 GB.
const COPY_PART_SIZE: usize = 8 * 1024 * 1024;

/// Cap on parts concurrently in flight on each side (ranged reads ahead of the
/// upload, and part uploads), which bounds the copy's memory at roughly
/// `2 * COPY_MAX_IN_FLIGHT_PARTS * COPY_PART_SIZE` per object.
const COPY_MAX_IN_FLIGHT_PARTS: usize = 4;

/// Attempts per part read. Every attempt is a fresh ranged request, so the
/// client's per-request timeout and retry budget apply to one part instead of
/// to the whole object.
const COPY_PART_ATTEMPTS: u32 = 6;

/// Copy one object from `src` to `dst`, returning its byte length. Plain GET +
/// PUT so it works across backends (s3 -> file, file -> gs, ...).
///
/// With `resume`, an object already present at the destination with the
/// source's size is kept: snapshot objects are immutable and uniquely named,
/// and a destination object only becomes visible once its upload completed,
/// so a retried copy picks up where the failed one stopped.
async fn copy_object(
    src: &Arc<dyn ObjectStore>,
    dst: &Arc<dyn ObjectStore>,
    from: &Path,
    to: &Path,
    resume: bool,
) -> Result<u64> {
    copy_object_with_part_size(src, dst, from, to, COPY_PART_SIZE, resume).await
}

/// Copy a cache-like range accelerator when it still exists.
///
/// Older binaries ignore the new manifest fields and their janitor may sweep
/// `.pidx` / `.nloc` objects while leaving the authoritative legacy sidecar or
/// Parquet body intact. A backup remains exact without those accelerators:
/// omit the missing object and let the caller clear its destination-manifest
/// descriptor so reads fall back and a later node merge rebuilds it.
async fn copy_optional_accelerator(
    src: &Arc<dyn ObjectStore>,
    dst: &Arc<dyn ObjectStore>,
    src_prefix: &Path,
    dst_prefix: &Path,
    relative: &str,
    resume: bool,
) -> Result<Option<u64>> {
    let from = Path::from(format!("{}/{}", src_prefix.as_ref(), relative));
    let to = Path::from(format!("{}/{}", dst_prefix.as_ref(), relative));
    // A source that is gone, at the first HEAD or at any read of the copy
    // (a sweep reclaimed it between the two), is an absent accelerator.
    // Every destination failure propagates: in particular a destination
    // multipart `NotFound` must not be mistaken for an absent source
    // accelerator and silently swallowed.
    match copy_object_tolerant(src, dst, &from, &to, COPY_PART_SIZE, resume).await? {
        CopyOutcome::Copied(size) => Ok(Some(size)),
        CopyOutcome::SourceMissing(_) => {
            debug!(
                path = relative,
                "optional snapshot accelerator is absent; omitting its destination descriptor"
            );
            Ok(None)
        }
    }
}

/// What [`copy_object_tolerant`] did.
enum CopyOutcome {
    Copied(u64),
    /// The source answered `NotFound` (to the HEAD or to a part read).
    /// Nothing was written at the destination: a multipart upload was
    /// aborted before completion, so it never became visible.
    SourceMissing(object_store::Error),
}

/// [`copy_object`] with the part size explicit so tests can force the
/// multipart path without allocating multi-MiB fixtures.
///
/// A large object is never read as one long GET: a stream that stays open for
/// minutes (throttled by the upload behind it) outlives the client's
/// per-request timeout, and the client's own body retries share one budget
/// for the whole object, so one multi-GB SST could fail the whole snapshot.
/// Each part is its own ranged request, read completely and retried on its
/// own, and pinned to the object's ETag where the store reports one. Never
/// buffers more than the bounded in-flight parts regardless of the object's
/// size, so a multi-GB compacted SST cannot OOM the process.
async fn copy_object_with_part_size(
    src: &Arc<dyn ObjectStore>,
    dst: &Arc<dyn ObjectStore>,
    from: &Path,
    to: &Path,
    part_size: usize,
    resume: bool,
) -> Result<u64> {
    match copy_object_tolerant(src, dst, from, to, part_size, resume).await? {
        CopyOutcome::Copied(size) => Ok(size),
        CopyOutcome::SourceMissing(error) => {
            tracing::warn!(path = %from, %error, "snapshot object copy failed: the source is gone");
            Err(Error::ObjectStore(error))
        }
    }
}

/// [`copy_object_with_part_size`] that reports a missing source as
/// [`CopyOutcome::SourceMissing`] instead of an error.
async fn copy_object_tolerant(
    src: &Arc<dyn ObjectStore>,
    dst: &Arc<dyn ObjectStore>,
    from: &Path,
    to: &Path,
    part_size: usize,
    resume: bool,
) -> Result<CopyOutcome> {
    let started = std::time::Instant::now();
    let meta = match src.head(from).await {
        Ok(meta) => meta,
        Err(error @ object_store::Error::NotFound { .. }) => {
            return Ok(CopyOutcome::SourceMissing(error))
        }
        Err(error) => return Err(Error::ObjectStore(error)),
    };
    let size = meta.size;
    if resume {
        match dst.head(to).await {
            Ok(existing) if existing.size == size => {
                debug!(path = %to, size, "snapshot object already copied; keeping it");
                return Ok(CopyOutcome::Copied(size));
            }
            Ok(_) | Err(object_store::Error::NotFound { .. }) => {}
            Err(error) => return Err(Error::ObjectStore(error)),
        }
    }
    let result = copy_object_parts(src, dst, from, to, part_size, size, meta.e_tag).await;
    match result {
        Ok(len) => Ok(CopyOutcome::Copied(len)),
        Err(PartsError::SourceMissing(error)) => Ok(CopyOutcome::SourceMissing(error)),
        Err(PartsError::Other(error)) => {
            tracing::warn!(
                path = %from,
                size,
                elapsed_ms = started.elapsed().as_millis() as u64,
                %error,
                "snapshot object copy failed"
            );
            Err(error)
        }
    }
}

/// A failed [`copy_object_parts`]: the source read answered `NotFound`, or
/// anything else (a destination error included).
enum PartsError {
    SourceMissing(object_store::Error),
    Other(Error),
}

impl From<Error> for PartsError {
    fn from(error: Error) -> Self {
        Self::Other(error)
    }
}

/// A source part read's error, with `NotFound` told apart.
fn source_read_error(error: Error) -> PartsError {
    match error {
        Error::ObjectStore(error @ object_store::Error::NotFound { .. }) => {
            PartsError::SourceMissing(error)
        }
        other => PartsError::Other(other),
    }
}

async fn copy_object_parts(
    src: &Arc<dyn ObjectStore>,
    dst: &Arc<dyn ObjectStore>,
    from: &Path,
    to: &Path,
    part_size: usize,
    size: u64,
    e_tag: Option<String>,
) -> std::result::Result<u64, PartsError> {
    let part = part_size.max(1) as u64;
    if size <= part {
        // An empty object has no range to read (a zero-length range is
        // invalid on some stores); its HEAD already proved it exists.
        let bytes = if size == 0 {
            bytes::Bytes::new()
        } else {
            read_part(src, from, 0..size, e_tag.as_deref())
                .await
                .map_err(source_read_error)?
        };
        let len = bytes.len() as u64;
        dst.put_opts(
            to,
            PutPayload::from(bytes),
            PutOptions::from(PutMode::Overwrite),
        )
        .await
        .map_err(|e| PartsError::Other(Error::ObjectStore(e)))?;
        return Ok(len);
    }

    let upload = dst
        .put_multipart(to)
        .await
        .map_err(|e| PartsError::Other(Error::ObjectStore(e)))?;
    let mut write = WriteMultipart::new_with_chunk_size(upload, part_size);
    let ranges = (0..size.div_ceil(part)).map(|i| i * part..((i + 1) * part).min(size));
    let e_tag = e_tag.as_deref();
    let mut parts = futures::stream::iter(ranges)
        .map(|range| read_part(src, from, range, e_tag))
        .buffered(COPY_MAX_IN_FLIGHT_PARTS);
    let streamed = async {
        let mut len = 0u64;
        while let Some(bytes) = parts.next().await {
            let bytes = bytes.map_err(source_read_error)?;
            len += bytes.len() as u64;
            // Backpressure: don't read the source faster than the parts
            // upload, or the copy degrades into buffering.
            write
                .wait_for_capacity(COPY_MAX_IN_FLIGHT_PARTS)
                .await
                .map_err(|e| PartsError::Other(Error::ObjectStore(e)))?;
            write.put(bytes);
        }
        if len != size {
            return Err(PartsError::Other(Error::precondition(format!(
                "snapshot object {from} read {len} bytes of {size}"
            ))));
        }
        Ok::<u64, PartsError>(len)
    }
    .await;
    drop(parts);
    match streamed {
        Ok(len) => {
            write
                .finish()
                .await
                .map_err(|e| PartsError::Other(Error::ObjectStore(e)))?;
            Ok(len)
        }
        Err(e) => {
            // Best effort: reclaim already-uploaded parts. The error we
            // surface is the copy failure, not the abort's.
            if let Err(abort_err) = write.abort().await {
                debug!(error = %abort_err, "failed to abort a partial multipart copy");
            }
            Err(e)
        }
    }
}

/// Read `range` of `from` completely, retrying the whole range on failure.
/// A changed ETag (the object was replaced, which snapshot objects never are)
/// or a missing object is not retried.
async fn read_part(
    src: &Arc<dyn ObjectStore>,
    from: &Path,
    range: std::ops::Range<u64>,
    e_tag: Option<&str>,
) -> Result<bytes::Bytes> {
    let mut attempt = 0u32;
    loop {
        attempt += 1;
        let options = object_store::GetOptions {
            range: Some(object_store::GetRange::Bounded(range.clone())),
            if_match: e_tag.map(str::to_owned),
            ..Default::default()
        };
        let read = async {
            let result = src.get_opts(from, options).await?;
            result.bytes().await
        }
        .await;
        match read {
            Ok(bytes) if bytes.len() as u64 == range.end - range.start => return Ok(bytes),
            Ok(bytes) => {
                return Err(Error::precondition(format!(
                    "snapshot object {from} returned {} bytes for range {}..{}",
                    bytes.len(),
                    range.start,
                    range.end
                )))
            }
            Err(
                error @ (object_store::Error::NotFound { .. }
                | object_store::Error::Precondition { .. }
                | object_store::Error::NotModified { .. }),
            ) => return Err(Error::ObjectStore(error)),
            Err(error) if attempt >= COPY_PART_ATTEMPTS => return Err(Error::ObjectStore(error)),
            Err(error) => {
                let backoff = std::time::Duration::from_millis(250u64 << (attempt - 1).min(5));
                tracing::info!(
                    path = %from,
                    start = range.start,
                    end = range.end,
                    attempt,
                    %error,
                    "snapshot part read failed; retrying"
                );
                tokio::time::sleep(backoff).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use namidb_core::id::{NamespaceId, NodeId};
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
    use namidb_core::value::Value;
    use object_store::memory::InMemory;

    use super::*;
    use crate::flush::NodeWriteRecord;
    use crate::ingest::WriterSession;
    use crate::manifest::ManifestStore;

    /// Delegating store that (a) counts multipart uploads started against it
    /// and (b), when `pins_prefix` is set, records for every GET of a data
    /// object (SST body, side-car, WAL segment) whether a retention pin lease
    /// existed at that moment. (b) proves the copy actually holds its pin
    /// while reading — equal results alone would pass even without the pin.
    #[derive(Debug)]
    struct ProbeStore {
        inner: Arc<dyn ObjectStore>,
        pins_prefix: Option<Path>,
        data_reads: AtomicUsize,
        unpinned_data_reads: AtomicUsize,
        multipart_uploads: AtomicUsize,
    }

    impl ProbeStore {
        fn new(inner: Arc<dyn ObjectStore>, pins_prefix: Option<Path>) -> Self {
            Self {
                inner,
                pins_prefix,
                data_reads: AtomicUsize::new(0),
                unpinned_data_reads: AtomicUsize::new(0),
                multipart_uploads: AtomicUsize::new(0),
            }
        }
    }

    impl std::fmt::Display for ProbeStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ProbeStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for ProbeStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.multipart_uploads.fetch_add(1, Ordering::SeqCst);
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if let Some(pins) = &self.pins_prefix {
                let key = location.as_ref();
                if key.contains("/sst/") || key.contains("/wal/") {
                    self.data_reads.fetch_add(1, Ordering::SeqCst);
                    let lease_present = self.inner.list(Some(pins)).try_next().await?.is_some();
                    if !lease_present {
                        self.unpinned_data_reads.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }
    }

    fn store() -> Arc<dyn ObjectStore> {
        Arc::new(InMemory::new())
    }

    fn paths(ns: &str) -> NamespacePaths {
        NamespacePaths::new("tenants", NamespaceId::new(ns).unwrap())
    }

    fn schema() -> Schema {
        SchemaBuilder::new()
            .label(LabelDef {
                name: "Person".into(),
                properties: vec![PropertyDef::new("name", DataType::Utf8, true).unwrap()],
            })
            .unwrap()
            .build()
    }

    fn person(name: &str) -> NodeWriteRecord {
        let mut props = BTreeMap::new();
        props.insert("name".into(), Value::Str(name.into()));
        NodeWriteRecord {
            properties: props,
            schema_version: 1,
            ..Default::default()
        }
    }

    async fn names_in(store: Arc<dyn ObjectStore>, paths: NamespacePaths) -> Vec<String> {
        let session = WriterSession::open(store, paths).await.unwrap();
        let snap = session.snapshot();
        let mut names: Vec<String> = snap
            .scan_label("Person")
            .await
            .unwrap()
            .iter()
            .filter_map(|n| match n.properties.get("name") {
                Some(Value::Str(s)) => Some(s.clone()),
                _ => None,
            })
            .collect();
        names.sort();
        names
    }

    #[tokio::test]
    async fn snapshot_round_trips_flushed_ssts_and_unflushed_wal() {
        let (src_store, src_paths) = (store(), paths("bk-src"));
        {
            let mut w = WriterSession::open(src_store.clone(), src_paths.clone())
                .await
                .unwrap();
            // Two nodes committed and flushed: they live in SSTs.
            w.upsert_node("Person", NodeId::new(), &person("Ada"))
                .unwrap();
            w.upsert_node("Person", NodeId::new(), &person("Grace"))
                .unwrap();
            w.commit_batch().await.unwrap();
            w.flush(schema()).await.unwrap();
            // A third node committed but NOT flushed: it lives in a WAL
            // segment the manifest still references.
            w.upsert_node("Person", NodeId::new(), &person("Lin"))
                .unwrap();
            w.commit_batch().await.unwrap();
        }

        // Back up to a fresh, separate store + namespace.
        let (dst_store, dst_paths) = (store(), paths("bk-dst"));
        let report = copy_namespace_snapshot(
            src_store,
            src_paths,
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            false,
        )
        .await
        .unwrap();
        assert!(report.objects_copied >= 1);

        // Opening the destination sees every node — SST-backed and WAL-backed.
        assert_eq!(
            names_in(dst_store, dst_paths).await,
            vec!["Ada", "Grace", "Lin"]
        );
    }

    #[tokio::test]
    async fn restored_snapshot_is_a_self_contained_version_zero() {
        let (src_store, src_paths) = (store(), paths("bk-ver-src"));
        {
            let mut w = WriterSession::open(src_store.clone(), src_paths.clone())
                .await
                .unwrap();
            // Several commits + a flush, so the source manifest version is > 0.
            for n in ["a", "b", "c"] {
                w.upsert_node("Person", NodeId::new(), &person(n)).unwrap();
                w.commit_batch().await.unwrap();
            }
            w.flush(schema()).await.unwrap();
            assert!(w.manifest_version() > 0, "source should be past version 0");
        }

        let (dst_store, dst_paths) = (store(), paths("bk-ver-dst"));
        let report = copy_namespace_snapshot(
            src_store,
            src_paths,
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            false,
        )
        .await
        .unwrap();
        assert!(report.source_version > 0);

        // On disk the restored manifest is renumbered to a self-contained
        // version 0, with no dangling references to versions never copied.
        let on_disk = ManifestStore::new(dst_store.clone(), dst_paths.clone())
            .load_current()
            .await
            .unwrap();
        assert_eq!(on_disk.manifest.version, 0);

        // And it opens cleanly (the writer then claims it and advances on).
        WriterSession::open(dst_store, dst_paths).await.unwrap();
    }

    /// A copy that stopped between its `v0.json` and its pointer wedges a
    /// plain retry (the v0 Create collides). [`delete_namespace_objects`]
    /// clears exactly that namespace — pointers included, siblings sharing a
    /// name prefix untouched — after which the retry succeeds.
    /// A failed HEAD of the legacy pointer is not proof of absence: the
    /// restore wipes a target it believes was never opened, so a throttled or
    /// failing store must surface as an error, not as "no pointer".
    #[tokio::test]
    async fn has_manifest_pointer_propagates_a_failed_head() {
        let faulty = Arc::new(crate::test_support::FaultStore::new(store()));
        let dst: Arc<dyn ObjectStore> = faulty.clone();
        let target = paths("bk-head-fault");
        assert!(
            !has_manifest_pointer(&dst, &target).await.unwrap(),
            "empty store: no pointer"
        );
        faulty.fail_heads();
        assert!(
            has_manifest_pointer(&dst, &target).await.is_err(),
            "a failed HEAD must not read as a missing pointer"
        );
    }

    #[tokio::test]
    async fn delete_namespace_objects_clears_an_interrupted_copy_for_retry() {
        let (src_store, src_paths) = (store(), paths("bk-clear-src"));
        {
            let mut w = WriterSession::open(src_store.clone(), src_paths.clone())
                .await
                .unwrap();
            w.upsert_node("Person", NodeId::new(), &person("Ada"))
                .unwrap();
            w.commit_batch().await.unwrap();
            w.flush(schema()).await.unwrap();
            w.upsert_node("Person", NodeId::new(), &person("Lin"))
                .unwrap();
            w.commit_batch().await.unwrap();
        }
        let dst_store = store();
        let (dst_paths, sibling) = (paths("bk-clear"), paths("bk-clear-2"));
        for target in [&dst_paths, &sibling] {
            copy_namespace_snapshot(
                src_store.clone(),
                src_paths.clone(),
                dst_store.clone(),
                target.clone(),
                None,
                false,
                false,
            )
            .await
            .unwrap();
        }
        // The interruption: every object landed except the pointers.
        let mut pointers: Vec<Path> = dst_store
            .list(Some(&dst_paths.pointer_dir()))
            .map_ok(|meta| meta.location)
            .try_collect()
            .await
            .unwrap();
        pointers.push(dst_paths.current_pointer());
        for location in pointers {
            dst_store.delete(&location).await.unwrap();
        }
        assert!(!has_manifest_pointer(&dst_store, &dst_paths).await.unwrap());
        let wedged = copy_namespace_snapshot(
            src_store.clone(),
            src_paths.clone(),
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            false,
        )
        .await
        .expect_err("the leftover v0 collides with the retry");
        assert!(matches!(wedged, Error::Precondition(_)), "got {wedged:?}");

        let deleted = delete_namespace_objects(&dst_store, &dst_paths)
            .await
            .unwrap();
        assert!(deleted > 1, "the copied objects are removed: {deleted}");
        let left: Vec<_> = dst_store
            .list(Some(&dst_paths.namespace_prefix()))
            .try_collect()
            .await
            .unwrap();
        assert!(left.is_empty(), "{left:?}");
        assert!(has_manifest_pointer(&dst_store, &sibling).await.unwrap());

        copy_namespace_snapshot(
            src_store,
            src_paths,
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            true,
        )
        .await
        .expect("a retry into the cleared namespace succeeds");
        assert_eq!(names_in(dst_store.clone(), dst_paths).await, ["Ada", "Lin"]);
        assert_eq!(names_in(dst_store, sibling).await, ["Ada", "Lin"]);
    }

    #[tokio::test]
    async fn refuses_to_clobber_a_live_destination_without_overwrite() {
        let (src_store, src_paths) = (store(), paths("bk-guard-src"));
        {
            let mut w = WriterSession::open(src_store.clone(), src_paths.clone())
                .await
                .unwrap();
            w.upsert_node("Person", NodeId::new(), &person("Ada"))
                .unwrap();
            w.commit_batch().await.unwrap();
            w.flush(schema()).await.unwrap();
        }
        let (dst_store, dst_paths) = (store(), paths("bk-guard-dst"));

        // First copy into a fresh destination succeeds.
        copy_namespace_snapshot(
            src_store.clone(),
            src_paths.clone(),
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            false,
        )
        .await
        .unwrap();

        // A second copy without overwrite is refused — the destination is live.
        let err = copy_namespace_snapshot(
            src_store.clone(),
            src_paths.clone(),
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            false,
        )
        .await
        .expect_err("must refuse to clobber a live destination");
        assert!(matches!(err, Error::Precondition(_)), "got {err:?}");

        // With overwrite, it proceeds.
        copy_namespace_snapshot(
            src_store, src_paths, dst_store, dst_paths, None, true, false,
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn snapshot_copies_every_side_car() {
        let (src_store, src_paths) = (store(), paths("bk-side-src"));
        let sc = SchemaBuilder::new()
            .label(LabelDef {
                name: "Person".into(),
                properties: vec![
                    PropertyDef::new("email", DataType::Utf8, true)
                        .unwrap()
                        .with_unique(true),
                    PropertyDef::new("city", DataType::Utf8, true)
                        .unwrap()
                        .with_indexed(true),
                ],
            })
            .unwrap()
            .label(LabelDef {
                name: "Admin".into(),
                properties: vec![],
            })
            .unwrap()
            .build();
        {
            let mut w = WriterSession::open(src_store.clone(), src_paths.clone())
                .await
                .unwrap();
            for (email, city) in [("a@x", "NYC"), ("b@x", "LA"), ("c@x", "SF")] {
                let mut props = BTreeMap::new();
                props.insert("email".into(), Value::Str(email.into()));
                props.insert("city".into(), Value::Str(city.into()));
                let rec = NodeWriteRecord {
                    properties: props,
                    schema_version: 1,
                    ..Default::default()
                };
                // Multi-label nodes so the flush emits a label-index side-car
                // alongside the unique (email) and equality (city) ones.
                w.upsert_node_with_labels(
                    ["Person".to_string(), "Admin".to_string()],
                    NodeId::new(),
                    &rec,
                )
                .unwrap();
            }
            w.commit_batch().await.unwrap();
            w.flush(sc).await.unwrap();
        }

        // Enumerate the side-car objects the source flush produced.
        let manifest = ManifestStore::new(src_store.clone(), src_paths.clone())
            .load_current()
            .await
            .unwrap()
            .manifest;
        let mut sidecars: Vec<String> = Vec::new();
        for sst in &manifest.ssts {
            if let Some(b) = &sst.bloom {
                sidecars.push(b.path.clone());
            }
            for u in &sst.unique_property_indices {
                sidecars.push(u.path.clone());
                if let Some(paged) = &u.paged {
                    sidecars.push(paged.path.clone());
                }
            }
            for e in &sst.equality_property_indices {
                sidecars.push(e.path.clone());
                if let Some(paged) = &e.paged {
                    sidecars.push(paged.path.clone());
                }
            }
            if let Some(l) = &sst.label_index {
                sidecars.push(l.path.clone());
            }
            if let Some(locator) = &sst.node_locator {
                sidecars.push(locator.path.clone());
                if let Some(properties) = &locator.property_pages {
                    sidecars.push(properties.path.clone());
                }
            }
            if let Some(point) = crate::manifest::edge_point_sidecar_path(sst) {
                sidecars.push(point);
            }
        }
        assert!(
            !sidecars.is_empty(),
            "a unique + indexed + multi-label schema should emit side-cars, got none"
        );

        let (dst_store, dst_paths) = (store(), paths("bk-side-dst"));
        copy_namespace_snapshot(
            src_store,
            src_paths,
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            false,
        )
        .await
        .unwrap();

        // Every side-car the manifest named exists at the destination.
        let dst_prefix = dst_paths.namespace_prefix();
        for rel in &sidecars {
            let key = Path::from(format!("{}/{}", dst_prefix.as_ref(), rel));
            assert!(
                dst_store.head(&key).await.is_ok(),
                "side-car missing at destination: {rel}"
            );
        }

        // Both labels round-trip (so the copied label index resolves).
        let restored = WriterSession::open(dst_store, dst_paths).await.unwrap();
        let snap = restored.snapshot();
        assert_eq!(snap.scan_label("Person").await.unwrap().len(), 3);
        assert_eq!(snap.scan_label("Admin").await.unwrap().len(), 3);
        let by_email = snap
            .lookup_node_by_property("Person", "email", "a@x")
            .await
            .unwrap();
        assert!(
            by_email.is_some(),
            "restored paged index + locator must probe"
        );
    }

    #[tokio::test]
    async fn snapshot_omits_swept_optional_accelerators_and_restores_exactly() {
        let (src_store, src_paths) = (store(), paths("bk-optional-swept-src"));
        let schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Person".into(),
                properties: vec![PropertyDef::new("key", DataType::Utf8, false)
                    .unwrap()
                    .with_unique(true)],
            })
            .unwrap()
            .build();
        {
            let mut writer = WriterSession::open(src_store.clone(), src_paths.clone())
                .await
                .unwrap();
            let mut properties = BTreeMap::new();
            properties.insert("key".into(), Value::Str("person-1".into()));
            writer
                .upsert_node(
                    "Person",
                    NodeId::from_uuid(uuid::Uuid::from_u128(1)),
                    &NodeWriteRecord {
                        properties,
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
            writer.commit_batch().await.unwrap();
            writer.flush(schema.clone()).await.unwrap();
        }

        // Model a rollback to a reader whose janitor did not understand the
        // optional fields: objects disappear, but the newer JSON manifest
        // still names them.
        let source_manifest = ManifestStore::new(src_store.clone(), src_paths.clone())
            .load_current()
            .await
            .unwrap()
            .manifest;
        let src_prefix = src_paths.namespace_prefix();
        let optional_paths: Vec<String> =
            source_manifest
                .ssts
                .iter()
                .flat_map(|sst| {
                    sst.unique_property_indices
                        .iter()
                        .filter_map(|index| index.paged.as_ref().map(|paged| paged.path.clone()))
                        .chain(sst.equality_property_indices.iter().filter_map(|index| {
                            index.paged.as_ref().map(|paged| paged.path.clone())
                        }))
                        .chain(
                            sst.node_locator
                                .as_ref()
                                .map(|locator| locator.path.clone()),
                        )
                        .chain(sst.node_locator.as_ref().and_then(|locator| {
                            locator
                                .property_pages
                                .as_ref()
                                .map(|properties| properties.path.clone())
                        }))
                        .chain(crate::manifest::edge_point_sidecar_path(sst))
                })
                .collect();
        assert!(!optional_paths.is_empty());
        for relative in &optional_paths {
            src_store
                .delete(&Path::from(format!("{}/{}", src_prefix.as_ref(), relative)))
                .await
                .unwrap();
        }

        let (dst_store, dst_paths) = (store(), paths("bk-optional-swept-dst"));
        copy_namespace_snapshot(
            src_store,
            src_paths,
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            true,
        )
        .await
        .unwrap();

        let restored_manifest = ManifestStore::new(dst_store.clone(), dst_paths.clone())
            .load_current()
            .await
            .unwrap()
            .manifest;
        for sst in restored_manifest
            .ssts
            .iter()
            .filter(|sst| sst.kind == crate::manifest::SstKind::Nodes)
        {
            assert!(sst.node_locator.is_none());
            assert!(sst
                .unique_property_indices
                .iter()
                .all(|index| index.paged.is_none()));
            assert!(sst
                .equality_property_indices
                .iter()
                .all(|index| index.paged.is_none()));
        }

        let mut restored = WriterSession::open(dst_store.clone(), dst_paths.clone())
            .await
            .unwrap();
        let found = restored
            .snapshot()
            .lookup_node_by_property("Person", "key", "person-1")
            .await
            .unwrap();
        assert!(
            found.is_some(),
            "legacy equality + Parquet authority must restore exactly"
        );
        assert!(
            restored.compaction_basis().needs_compaction(),
            "cleared optional descriptors schedule one online rebuild"
        );
        restored.compact_l0(&schema).await.unwrap();
        let rebuilt_manifest = ManifestStore::new(dst_store, dst_paths)
            .load_current()
            .await
            .unwrap()
            .manifest;
        let rebuilt = &rebuilt_manifest.ssts;
        assert!(rebuilt
            .iter()
            .filter(|sst| sst.kind == crate::manifest::SstKind::Nodes)
            .all(|sst| sst
                .node_locator
                .as_ref()
                .is_some_and(|locator| locator.property_pages.is_some())
                && sst.equality_property_indices.iter().all(|index| {
                    index.format == crate::manifest::PropertyIndexFormat::PagedV1
                        || index.paged.is_some()
                        || index.paged_build_unsupported
                })));
    }

    /// Source store whose optional accelerators vanish between the copy's
    /// HEAD and its first GET (a sweep reclaimed them mid-copy), and whose
    /// `fail_puts_of` destination writes fail.
    #[derive(Debug)]
    struct VanishingStore {
        inner: Arc<dyn ObjectStore>,
        vanish: Vec<String>,
        vanished: AtomicUsize,
        fail_puts_of: Option<String>,
    }

    impl std::fmt::Display for VanishingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "VanishingStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for VanishingStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            if self
                .fail_puts_of
                .as_deref()
                .is_some_and(|suffix| location.as_ref().ends_with(suffix))
            {
                return Err(object_store::Error::Generic {
                    store: "vanishing",
                    source: "injected destination failure".into(),
                });
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if !options.head
                && self
                    .vanish
                    .iter()
                    .any(|relative| location.as_ref().ends_with(relative.as_str()))
            {
                self.inner.delete(location).await?;
                self.vanished.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }
    }

    /// G5: an optional accelerator that a sweep deletes after the copy's
    /// HEAD and before its GET is omitted (its descriptor cleared), and the
    /// clone restores exactly. A mandatory object vanishing the same way,
    /// and a destination write failing, still fail the copy.
    #[tokio::test]
    async fn an_accelerator_deleted_between_head_and_get_is_omitted() {
        let schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Person".into(),
                properties: vec![PropertyDef::new("key", DataType::Utf8, false)
                    .unwrap()
                    .with_unique(true)],
            })
            .unwrap()
            .build();
        let build = |name: &'static str| {
            let schema = schema.clone();
            async move {
                let (src_store, src_paths) = (store(), paths(name));
                let mut writer = WriterSession::open(src_store.clone(), src_paths.clone())
                    .await
                    .unwrap();
                let mut properties = BTreeMap::new();
                properties.insert("key".into(), Value::Str("person-1".into()));
                writer
                    .upsert_node(
                        "Person",
                        NodeId::from_uuid(uuid::Uuid::from_u128(1)),
                        &NodeWriteRecord {
                            properties,
                            schema_version: 1,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                writer.commit_batch().await.unwrap();
                writer.flush(schema).await.unwrap();
                let manifest = ManifestStore::new(src_store.clone(), src_paths.clone())
                    .load_current()
                    .await
                    .unwrap()
                    .manifest;
                (src_store, src_paths, manifest)
            }
        };

        let (src_store, src_paths, manifest) = build("bk-vanish-src").await;
        let accelerators: Vec<String> = manifest
            .ssts
            .iter()
            .flat_map(|sst| {
                sst.unique_property_indices
                    .iter()
                    .filter_map(|index| index.paged.as_ref().map(|paged| paged.path.clone()))
                    .chain(
                        sst.node_locator
                            .as_ref()
                            .map(|locator| locator.path.clone()),
                    )
                    .chain(crate::manifest::edge_point_sidecar_path(sst))
            })
            .collect();
        assert!(!accelerators.is_empty());
        let vanishing = Arc::new(VanishingStore {
            inner: src_store.clone(),
            vanish: accelerators.clone(),
            vanished: AtomicUsize::new(0),
            fail_puts_of: None,
        });
        let (dst_store, dst_paths) = (store(), paths("bk-vanish-dst"));
        copy_namespace_snapshot(
            vanishing.clone() as Arc<dyn ObjectStore>,
            src_paths.clone(),
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            true,
        )
        .await
        .expect("a vanished accelerator is omitted, not a failure");
        assert!(vanishing.vanished.load(Ordering::SeqCst) >= 1);
        let restored = ManifestStore::new(dst_store.clone(), dst_paths.clone())
            .load_current()
            .await
            .unwrap()
            .manifest;
        for sst in restored
            .ssts
            .iter()
            .filter(|sst| sst.kind == crate::manifest::SstKind::Nodes)
        {
            assert!(sst.node_locator.is_none());
            assert!(sst
                .unique_property_indices
                .iter()
                .all(|index| index.paged.is_none()));
        }
        let reopened = WriterSession::open(dst_store.clone(), dst_paths.clone())
            .await
            .unwrap();
        assert!(reopened
            .snapshot()
            .lookup_node_by_property("Person", "key", "person-1")
            .await
            .unwrap()
            .is_some());

        // A mandatory body vanishing mid-copy still fails it.
        let (src_store, src_paths, manifest) = build("bk-vanish-mandatory").await;
        let body = manifest
            .ssts
            .iter()
            .find(|sst| sst.kind == crate::manifest::SstKind::Nodes)
            .unwrap()
            .path
            .clone();
        let vanishing = Arc::new(VanishingStore {
            inner: src_store,
            vanish: vec![body],
            vanished: AtomicUsize::new(0),
            fail_puts_of: None,
        });
        let (dst_store, dst_paths) = (store(), paths("bk-vanish-mandatory-dst"));
        let err = copy_namespace_snapshot(
            vanishing as Arc<dyn ObjectStore>,
            src_paths,
            dst_store,
            dst_paths,
            None,
            false,
            true,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::ObjectStore(object_store::Error::NotFound { .. })
            ),
            "{err:?}"
        );

        // A destination failure on an accelerator stays fatal.
        let (src_store, src_paths, manifest) = build("bk-vanish-dst-fails").await;
        let locator = manifest
            .ssts
            .iter()
            .find_map(|sst| sst.node_locator.as_ref().map(|l| l.path.clone()))
            .expect("the flush wrote a node locator");
        let failing_dst = Arc::new(VanishingStore {
            inner: store(),
            vanish: Vec::new(),
            vanished: AtomicUsize::new(0),
            fail_puts_of: Some(locator),
        });
        let err = copy_namespace_snapshot(
            src_store,
            src_paths,
            failing_dst as Arc<dyn ObjectStore>,
            paths("bk-vanish-dst-fails-dst"),
            None,
            false,
            true,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("injected"), "{err:?}");
    }

    /// Plan item 9 (25 TB readiness): a backup taken over an Active
    /// Search-LSM generation must round-trip the barrier, the delta segments
    /// and the manifest state so the DESTINATION still selects the native
    /// plan and serves identical results — restoring into a flat-scanning
    /// namespace would be a silent 1000x regression at scale.
    #[cfg(all(feature = "vector-index", feature = "text-index"))]
    #[tokio::test]
    async fn snapshot_round_trips_active_search_generations() {
        use crate::manifest::TextIndexDescriptor;
        use crate::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
        use crate::search_lsm::{
            select_search_read_plan, validate_search_barrier, SearchLsmKind, SearchReadPlan,
        };

        let (src_store, src_paths) = (store(), paths("bk-search-src"));
        let dim = 4u32;
        let doc_schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![
                    PropertyDef::new("embedding", DataType::FloatVector { dim }, true).unwrap(),
                    PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                ],
            })
            .unwrap()
            .build();
        let probe = vec![1.0f32, 0.0, 0.0, 0.0];
        let source_hits;
        let source_text;
        {
            let mut w = WriterSession::open(src_store.clone(), src_paths.clone())
                .await
                .unwrap();
            w.register_vector_index(
                VectorIndexDescriptor {
                    name: "doc_emb".into(),
                    label: "Doc".into(),
                    property: "embedding".into(),
                    dim,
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
            w.register_text_index(
                TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
                false,
            )
            .await
            .unwrap();
            for ordinal in 0..12u64 {
                let mut properties = BTreeMap::new();
                let mut embedding = vec![0.0f32; dim as usize];
                embedding[0] = 1.0;
                embedding[1] = ordinal as f32 / 12.0;
                properties.insert("embedding".into(), Value::Vec(embedding));
                properties.insert(
                    "body".into(),
                    Value::Str(if ordinal % 3 == 0 {
                        format!("alpha doc {ordinal}")
                    } else {
                        format!("plain doc {ordinal}")
                    }),
                );
                w.upsert_node(
                    "Doc",
                    NodeId::new(),
                    &NodeWriteRecord {
                        properties,
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
                if ordinal == 5 {
                    w.flush(doc_schema.clone()).await.unwrap();
                }
            }
            w.flush(doc_schema.clone()).await.unwrap();

            // Two flushes -> an Active generation with delta segments.
            let snap = w.snapshot();
            source_hits = snap
                .try_vector_search_with_point_count("doc_emb", &probe, 3, 32)
                .await
                .unwrap()
                .expect("the source must serve natively before the backup")
                .0;
            source_text = snap
                .text_search("doc_ft", "Doc", &crate::text::parse_query("alpha"), None)
                .await
                .unwrap()
                .expect("the source text generation must serve natively");
        }

        let (dst_store, dst_paths) = (store(), paths("bk-search-dst"));
        copy_namespace_snapshot(
            src_store,
            src_paths,
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            true, // verify: every copied object re-read and length-checked
        )
        .await
        .unwrap();

        let manifest_store = ManifestStore::new(dst_store.clone(), dst_paths.clone());
        let restored = manifest_store.load_current().await.unwrap();
        for (kind, name) in [
            (SearchLsmKind::Vector, "doc_emb"),
            (SearchLsmKind::Text, "doc_ft"),
        ] {
            let plan = select_search_read_plan(&restored.manifest, kind, name);
            let SearchReadPlan::ActiveSegments {
                state,
                barrier_sst_id,
            } = plan
            else {
                panic!("restored {name} must select the native plan, got {plan:?}");
            };
            // The copied barrier body must still authenticate the state.
            let barrier = restored
                .manifest
                .ssts
                .iter()
                .find(|descriptor| descriptor.id == barrier_sst_id)
                .expect("restored barrier descriptor");
            let absolute = object_store::path::Path::from(format!(
                "{}/{}",
                dst_paths.namespace_prefix().as_ref(),
                barrier.path
            ));
            let body = dst_store
                .get(&absolute)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            validate_search_barrier(&state, &body).expect("copied barrier authenticates");
        }

        // And the destination actually serves, byte-identically.
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snap = crate::read::Snapshot::new(restored, &view, dst_store, dst_paths);
        let restored_hits = snap
            .try_vector_search_with_point_count("doc_emb", &probe, 3, 32)
            .await
            .unwrap()
            .expect("the restored vector generation must serve natively")
            .0;
        assert_eq!(restored_hits, source_hits, "restored KNN must match source");
        let restored_text = snap
            .text_search("doc_ft", "Doc", &crate::text::parse_query("alpha"), None)
            .await
            .unwrap()
            .expect("the restored text generation must serve natively");
        assert_eq!(
            restored_text, source_text,
            "restored BM25 must match source"
        );
    }

    #[tokio::test]
    async fn snapshot_round_trips_empty_namespace() {
        let (src_store, src_paths) = (store(), paths("bk-empty-src"));
        // Bootstrap only — no commits, so no SSTs and no WAL segments.
        WriterSession::open(src_store.clone(), src_paths.clone())
            .await
            .unwrap();

        let (dst_store, dst_paths) = (store(), paths("bk-empty-dst"));
        let report = copy_namespace_snapshot(
            src_store,
            src_paths,
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            false,
        )
        .await
        .unwrap();
        // The manifest body, the pointer, and the advisory current.json.
        assert_eq!(report.objects_copied, 3);

        // The restored empty namespace opens cleanly and carries no nodes.
        assert!(names_in(dst_store, dst_paths).await.is_empty());
    }

    #[tokio::test]
    async fn verify_passes_on_a_clean_copy_and_catches_a_missing_object() {
        let (src_store, src_paths) = (store(), paths("bk-verify-src"));
        {
            let mut w = WriterSession::open(src_store.clone(), src_paths.clone())
                .await
                .unwrap();
            w.upsert_node("Person", NodeId::new(), &person("Ada"))
                .unwrap();
            w.commit_batch().await.unwrap();
            w.flush(schema()).await.unwrap();
        }
        let (dst_store, dst_paths) = (store(), paths("bk-verify-dst"));

        // Clean copy with verify → succeeds.
        copy_namespace_snapshot(
            src_store.clone(),
            src_paths.clone(),
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            true,
        )
        .await
        .expect("verify passes on a clean copy");

        // A second copy with one SST body deleted before verify → must fail
        // loudly rather than report a healthy-but-truncated snapshot.
        let (dst2_store, dst2_paths) = (store(), paths("bk-verify-dst2"));
        copy_namespace_snapshot(
            src_store,
            src_paths,
            dst2_store.clone(),
            dst2_paths.clone(),
            None,
            false,
            false,
        )
        .await
        .unwrap();
        // Delete the first SST body the restored manifest references.
        let dst_ms = ManifestStore::new(dst2_store.clone(), dst2_paths.clone());
        let m = dst_ms.load_current().await.unwrap().manifest;
        let first_sst = &m.ssts[0];
        let rel = first_sst.path.as_str();
        let p = object_store::path::Path::from(format!(
            "{}/{}",
            dst2_paths.namespace_prefix().as_ref(),
            rel
        ));
        dst2_store.delete(&p).await.unwrap();
        let err = copy_namespace_snapshot(
            store(), // fresh src is fine; verify inspects dst
            paths("bk-verify-src-3"),
            dst2_store,
            dst2_paths,
            None,
            true, // overwrite so the copy re-runs; verify then catches the gap
            true,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().to_lowercase().contains("verify"),
            "expected a verify failure, got: {err}"
        );
    }

    /// The copy must hold a retention pin lease over EVERY data read (so the
    /// source's orphan sweep keeps the pinned closure alive mid-copy) and
    /// release the lease once it finishes.
    #[tokio::test]
    async fn copy_holds_a_pin_lease_over_every_data_read_and_releases_it() {
        let src_inner = store();
        let src_paths = paths("bk-pin-src");
        {
            let mut w = WriterSession::open(src_inner.clone(), src_paths.clone())
                .await
                .unwrap();
            // Flushed rows (SST reads) plus an unflushed commit (a WAL read).
            w.upsert_node("Person", NodeId::new(), &person("Ada"))
                .unwrap();
            w.commit_batch().await.unwrap();
            w.flush(schema()).await.unwrap();
            w.upsert_node("Person", NodeId::new(), &person("Lin"))
                .unwrap();
            w.commit_batch().await.unwrap();
        }

        let probe = Arc::new(ProbeStore::new(
            src_inner.clone(),
            Some(src_paths.pins_dir()),
        ));
        let src: Arc<dyn ObjectStore> = probe.clone();
        let (dst_store, dst_paths) = (store(), paths("bk-pin-dst"));
        copy_namespace_snapshot(
            src,
            src_paths.clone(),
            dst_store.clone(),
            dst_paths.clone(),
            None,
            false,
            false,
        )
        .await
        .unwrap();

        assert!(
            probe.data_reads.load(Ordering::SeqCst) >= 2,
            "the copy must have read SST and WAL bodies through the probe"
        );
        assert_eq!(
            probe.unpinned_data_reads.load(Ordering::SeqCst),
            0,
            "every data read must happen under a live pin lease"
        );

        // The lease is released once the copy completes.
        let mut pins = src_inner.list(Some(&src_paths.pins_dir()));
        assert!(
            pins.try_next().await.unwrap().is_none(),
            "the pin lease must be released after the copy"
        );

        // And the destination still round-trips.
        assert_eq!(names_in(dst_store, dst_paths).await, vec!["Ada", "Lin"]);
    }

    /// An object larger than one part must stream through a multipart upload
    /// (never the whole body in one buffer) and land byte-identical; objects
    /// at or below one part take the buffered PUT fast path.
    #[tokio::test]
    async fn streaming_copy_round_trips_an_object_larger_than_one_part() {
        let src = store();
        let probe = Arc::new(ProbeStore::new(store(), None));
        let dst: Arc<dyn ObjectStore> = probe.clone();

        // 10 KiB body, 1 KiB parts → 10 parts through the multipart path.
        let body: Vec<u8> = (0..10 * 1024u32).map(|i| (i % 251) as u8).collect();
        let from = Path::from("src/big.bin");
        let to = Path::from("dst/big.bin");
        src.put(&from, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let n = copy_object_with_part_size(&src, &dst, &from, &to, 1024, false)
            .await
            .unwrap();
        assert_eq!(n, body.len() as u64);
        assert_eq!(
            probe.multipart_uploads.load(Ordering::SeqCst),
            1,
            "an object larger than one part must stream via multipart"
        );
        let copied = dst.get(&to).await.unwrap().bytes().await.unwrap();
        assert_eq!(
            copied.as_ref(),
            body.as_slice(),
            "copy must be byte-identical"
        );

        // At or below one part: plain buffered PUT, no new multipart upload.
        let small = b"tiny".to_vec();
        let from_small = Path::from("src/small.bin");
        let to_small = Path::from("dst/small.bin");
        src.put(&from_small, PutPayload::from(small.clone()))
            .await
            .unwrap();
        let n = copy_object_with_part_size(&src, &dst, &from_small, &to_small, 1024, false)
            .await
            .unwrap();
        assert_eq!(n, small.len() as u64);
        assert_eq!(
            probe.multipart_uploads.load(Ordering::SeqCst),
            1,
            "a small object must not start a multipart upload"
        );
        let copied = dst.get(&to_small).await.unwrap().bytes().await.unwrap();
        assert_eq!(copied.as_ref(), small.as_slice());
    }

    /// Source that records every GET and fails the first read of each range,
    /// and refuses to serve a large object as one unbounded GET, the way a
    /// per-request timeout cuts a long stream.
    #[derive(Debug)]
    struct FlakyStore {
        inner: Arc<dyn ObjectStore>,
        max_unranged: u64,
        gets: std::sync::Mutex<Vec<Option<std::ops::Range<u64>>>>,
        failed: std::sync::Mutex<std::collections::HashSet<(u64, u64)>>,
    }

    impl std::fmt::Display for FlakyStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FlakyStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for FlakyStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            let range = match &options.range {
                Some(object_store::GetRange::Bounded(r)) => Some(r.clone()),
                None => None,
                Some(other) => panic!("unexpected range form {other:?}"),
            };
            if options.head {
                return self.inner.get_opts(location, options).await;
            }
            self.gets.lock().unwrap().push(range.clone());
            let cut = || object_store::Error::Generic {
                store: "flaky",
                source: "request or response body error".into(),
            };
            match range {
                None => {
                    let size = self.inner.head(location).await?.size;
                    if size > self.max_unranged {
                        return Err(cut());
                    }
                }
                Some(r) => {
                    if self.failed.lock().unwrap().insert((r.start, r.end)) {
                        return Err(cut());
                    }
                }
            }
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }
    }

    /// A large object is read in part-sized ranges, each retried on its own,
    /// so a store that cuts long or flaky requests still yields an exact copy.
    #[tokio::test]
    async fn large_object_copy_reads_bounded_ranges_and_retries_each_part() {
        let inner = store();
        let body: Vec<u8> = (0..10 * 1024u32 + 17).map(|i| (i % 253) as u8).collect();
        let from = Path::from("src/big.bin");
        inner
            .put(&from, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let flaky = Arc::new(FlakyStore {
            inner,
            max_unranged: 1024,
            gets: Default::default(),
            failed: Default::default(),
        });
        let src: Arc<dyn ObjectStore> = flaky.clone();
        let dst = store();
        let to = Path::from("dst/big.bin");
        let n = copy_object_with_part_size(&src, &dst, &from, &to, 1024, false)
            .await
            .unwrap();
        assert_eq!(n, body.len() as u64);
        let copied = dst.get(&to).await.unwrap().bytes().await.unwrap();
        assert_eq!(
            copied.as_ref(),
            body.as_slice(),
            "copy must be byte-identical"
        );
        let gets = flaky.gets.lock().unwrap().clone();
        assert!(
            gets.iter()
                .all(|r| matches!(r, Some(r) if r.end - r.start <= 1024)),
            "every read is one bounded part: {gets:?}"
        );
        let parts = body.len().div_ceil(1024);
        assert_eq!(
            gets.len(),
            2 * parts,
            "each part failed once and was retried once"
        );
    }

    /// A resumed copy keeps a destination object of the right size and
    /// re-copies one whose size differs.
    #[tokio::test]
    async fn a_resumed_copy_keeps_objects_already_at_the_destination() {
        let inner = store();
        let body: Vec<u8> = (0..4096u32).map(|i| (i % 7) as u8).collect();
        let from = Path::from("src/obj.bin");
        inner
            .put(&from, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let flaky = Arc::new(FlakyStore {
            inner,
            max_unranged: u64::MAX,
            gets: Default::default(),
            failed: Default::default(),
        });
        let src: Arc<dyn ObjectStore> = flaky.clone();
        let dst = store();
        let to = Path::from("dst/obj.bin");
        copy_object_with_part_size(&src, &dst, &from, &to, 1024, false)
            .await
            .unwrap();
        let reads = flaky.gets.lock().unwrap().len();
        let n = copy_object_with_part_size(&src, &dst, &from, &to, 1024, true)
            .await
            .unwrap();
        assert_eq!(n, body.len() as u64);
        assert_eq!(flaky.gets.lock().unwrap().len(), reads, "nothing re-read");

        dst.put(&to, PutPayload::from(vec![1u8; 10])).await.unwrap();
        copy_object_with_part_size(&src, &dst, &from, &to, 1024, true)
            .await
            .unwrap();
        let copied = dst.get(&to).await.unwrap().bytes().await.unwrap();
        assert_eq!(
            copied.as_ref(),
            body.as_slice(),
            "a short leftover is replaced"
        );
    }

    /// An empty object is copied without a range read: a zero-length range
    /// is invalid on the local filesystem store.
    #[tokio::test]
    async fn an_empty_object_copies_on_a_file_store() {
        let dir = tempfile::tempdir().unwrap();
        let local: Arc<dyn ObjectStore> =
            Arc::new(object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap());
        let from = Path::from("src/empty.bin");
        local
            .put(&from, PutPayload::from(Vec::<u8>::new()))
            .await
            .unwrap();
        let to = Path::from("dst/empty.bin");
        let n = copy_object_with_part_size(&local, &local, &from, &to, 1024, false)
            .await
            .unwrap();
        assert_eq!(n, 0);
        let copied = local.get(&to).await.unwrap().bytes().await.unwrap();
        assert!(copied.is_empty());
    }
}

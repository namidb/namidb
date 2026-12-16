//! Stateless janitor for orphaned SST + bloom side-car objects and
//! superseded manifest snapshots.
//!
//! ## Why orphans exist
//!
//! Several legitimate code paths in `namidb-storage` produce objects that
//! survive without being referenced by the current manifest:
//!
//! - **Flush failure between PUT and CAS.** [`crate::flush::flush`] writes
//! SST + bloom bodies via `PutMode::Create`, then commits a manifest
//! version that references them. If the manifest CAS loses, the bodies
//! stay; nothing dangerous, just paid storage. RFC-002 §4 explicitly
//! names "fail-fast with orphans" as the chosen tradeoff over two-phase
//! commit.
//! - **Compaction.** [`crate::compact::compact_l0_to_l1`] removes the
//! source L0 descriptors from the manifest after the L1 SST commits,
//! but the source bodies in `sst/level0/` remain readable. Any reader
//! pinned at the pre-compaction manifest version still relies on them.
//! - **Crashed writers.** A process can die after `wal_store.append_segment`
//! but before the manifest CAS, leaving a WAL segment unreferenced.
//! - **Flushed WAL segments.** A flush clears `wal_segments` from the new
//! manifest version but never deletes the segment objects, so every
//! commit leaves one immutable `wal/<seq>.wal` behind forever — and
//! `WriterSession::open` LISTs the whole `wal/` prefix, so cold-open
//! cost grows with total history, not live state.
//! - **Superseded memtable snapshots.** `memtable_snapshot.bin` is
//! overwritten in place but a commit or flush can strand it bound to a WAL
//! closure the current manifest no longer references (recovery already
//! ignores it; the object is pure storage cost).
//!
//! ## What the janitor does
//!
//! 0. Lists `manifest/pins/` for retention pin leases ([`crate::pin`]).
//! Every unexpired floor lease lowers the retention horizon to its pinned
//! version, so a cross-process reader keeps the closure it is reading
//! alive; a point lease (a running backup) keeps exactly its version's
//! closure; a window lease (the restore point window,
//! [`crate::restore_point`]) keeps every manifest body from its version up
//! plus every object written since the window opened. Expired leases are
//! ignored and deleted.
//! 1. Loads `manifest/current.json` and, for every manifest version from
//! the caller-supplied retention horizon to current, unions the "live"
//! relative paths (SST body, bloom side-car, unique/equality/label index
//! side-cars). The horizon is the oldest version any live reader is
//! pinned to (RFC-027), so a reader still reading an old version keeps
//! every object that version needs in the live set.
//! 2. Lists the namespace's `sst/` prefix recursively and discovers every
//! canonical numeric `levelN/` present. The configured max level remains a
//! compatibility hint, not a correctness boundary: a failed compaction CAS
//! can strand its output one level deeper than every retained manifest.
//! 3. For every listed object not in the live set, checks its
//! `last_modified` age. Any object younger than `min_age` is skipped —
//! this is a secondary guard against an in-flight writer whose body PUT
//! succeeded a moment ago and whose manifest CAS is still in flight (the
//! object is referenced by no version yet).
//! 4. Older objects are reported as orphans and (when `delete = true`)
//! removed via `ObjectStore::delete`.
//! 5. Lists `manifest/` and reclaims every `manifest/v{N}.json` whose version
//! `N` is strictly below the horizon — a retired version no live reader can
//! load — under the same `min_age` guard. `current.json` and every version
//! at or above the horizon are kept. Without this the `manifest/` prefix
//! grows by one immutable snapshot per commit forever.
//! 6. Lists `wal/` and reclaims every segment referenced by no retained
//! manifest version, under the same `min_age` guard (see the deletion
//! rule inline at the sweep). Also removes a stale `memtable_snapshot.bin`
//! once its exact WAL binding no longer matches the current manifest.
//! 7. Lists `build/` (resumable index builds, [`crate::search_build`]). A job
//! whose lease (`manifest/pins/build-<job>.json`) is live and whose latest
//! checkpoint still applies to the current manifest keeps that checkpoint
//! and the chunks it names; every other object of it (superseded folds, a
//! crash between a chunk upload and its checkpoint) and every object of a
//! dead job (no checkpoint, an expired lease, an index that was dropped,
//! re-created or migrated) is reclaimed once older than `min_age`, with the
//! dead job's lease. The basis closure a live build lease keeps is reported
//! as `build_basis_retained`.
//!
//! ## Safety
//!
//! The retention horizon is the correctness mechanism: an object the sweep
//! deletes is referenced by no manifest version at or above the horizon, so
//! no live reader can reach it. This covers both compaction inputs merged
//! away before the horizon and orphans from failed commits, with no
//! time-based guess. `min_age` remains as a small secondary guard for the
//! body-PUT-then-CAS race; `delete = false` keeps a dry-run available for
//! operators who want to review a run before trusting it.

use std::collections::HashSet;

use chrono::Utc;
use futures::TryStreamExt;
use object_store::ObjectStoreExt;
use tracing::{debug, instrument, warn};

use crate::error::{Error, Result};
use crate::manifest::ManifestStore;

/// Outcome of a [`sweep_orphans`] invocation. All counters reflect the
/// behaviour requested by the caller — when `delete = false` (dry run),
/// `orphans_deleted` is always zero and `bytes_freed` reports what *would*
/// be freed.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct JanitorReport {
    /// Distinct objects classified as orphan (not referenced by the
    /// current manifest, older than `min_age`).
    pub orphans_found: usize,
    /// Objects actually deleted by this run. Equal to `orphans_found`
    /// when `delete = true`; zero otherwise.
    pub orphans_deleted: usize,
    /// Bytes freed (or that would have been freed in dry-run mode).
    pub bytes_freed: u64,
    /// Objects that are unreferenced but were spared because their
    /// `last_modified` falls within `min_age`. These are the candidates
    /// the operator should re-evaluate on the next sweep.
    pub skipped_too_young: usize,
    /// Unreferenced `sst/` objects kept because a compaction step was in
    /// flight beside this pass and they are younger than it
    /// ([`SweepOptions::in_flight`]): a running step's outputs, not yet
    /// installed. Not counted in `skipped_too_young`.
    pub skipped_in_flight: usize,
    /// Basis versions of compaction steps in flight beside this pass that
    /// it kept below its horizon ([`SweepOptions::in_flight`]).
    pub in_flight_versions_kept: usize,
    /// Superseded manifest snapshots (`manifest/v{N}.json` strictly below the
    /// retention horizon) reclaimable this sweep. Like `orphans_found`, this is
    /// the candidate count and is populated in dry-run too; the bodies are
    /// physically removed only when `delete = true` (consult the caller's
    /// dry-run flag). Counted separately from `orphans_found` because a retired
    /// manifest version is not an orphan — it is a version no live reader can
    /// still load, reclaimable by the same retention-horizon argument.
    pub manifest_snapshots_reclaimed: usize,
    /// Bytes held by the manifest snapshots in `manifest_snapshots_reclaimed`
    /// (freed when `delete = true`, otherwise what *would* be freed).
    pub manifest_bytes_freed: u64,
    /// Superseded pointer files (`manifest/pointer/p<N>.json` strictly below the
    /// retention horizon, RFC-029) reclaimable this sweep. Counted separately
    /// from `manifest_snapshots_reclaimed` for the same reason: a retired
    /// pointer is not an orphan, it is a version no live reader can still load.
    /// Keeping every pointer at or above the horizon also keeps the family
    /// contiguous, which is what makes `load_current`'s forward HEAD probe
    /// gap-safe. Populated in dry-run too; bodies removed only when
    /// `delete = true`.
    pub pointer_files_reclaimed: usize,
    /// Bytes held by the pointer files in `pointer_files_reclaimed` (freed when
    /// `delete = true`, otherwise what *would* be freed).
    pub pointer_bytes_freed: u64,
    /// Dead WAL segments (`wal/<seq>.wal` referenced by no manifest version
    /// at or above the retention horizon, older than `min_age`) reclaimable
    /// this sweep. Populated in dry-run too; bodies removed only when
    /// `delete = true`. Counted separately from `orphans_found` because a
    /// flushed segment is not an orphan — every retained version stopped
    /// referencing it on purpose.
    pub wal_segments_reclaimed: usize,
    /// Bytes held by the segments in `wal_segments_reclaimed` (freed when
    /// `delete = true`, otherwise what *would* be freed).
    pub wal_bytes_freed: u64,
    /// Stale `memtable_snapshot.bin` objects reclaimable this sweep (0 or 1:
    /// there is one snapshot path per namespace). Stale means its exact v2
    /// `wal_segments` binding differs from the current manifest, so current
    /// recovery cannot consume it. Populated in dry-run too; the body is
    /// removed only when `delete = true`.
    pub memtable_snapshots_reclaimed: usize,
    /// Bytes held by the snapshot in `memtable_snapshots_reclaimed` (freed
    /// when `delete = true`, otherwise what *would* be freed).
    pub memtable_snapshot_bytes_freed: u64,
    /// Unexpired retention pin leases (`manifest/pins/`, see [`crate::pin`])
    /// found by this sweep. Each one lowered the retention horizon to at most
    /// its pinned version, so the closure a cross-process reader (a running
    /// backup) depends on stayed live.
    pub pins_honoured: usize,
    /// Expired pin leases reclaimable this sweep. Ignored for the horizon and
    /// (when `delete = true`) removed, so a crashed holder cannot pin the
    /// namespace forever. Populated in dry-run too.
    pub expired_pins_reclaimed: usize,
    /// `true` when the pre-delete pin re-check found a lease that landed
    /// while the live set was being built, pinning a version below this
    /// sweep's horizon: nothing was deleted this pass; the next tick
    /// recomputes with the lease in view.
    pub aborted_by_pin: bool,
    /// `true` when the pass stopped at its budget
    /// ([`SweepOptions::deadline`]) with deletions still to do, or (with a
    /// deadline) left retired manifest versions unloaded
    /// ([`SweepOptions::max_retired_versions`], or the middle of its budget).
    /// Everything it did delete was reclaimable; the rest is left for the
    /// next pass, which lists again. The store accounting of such a pass is
    /// partial.
    pub stopped_by_budget: bool,
    /// Unreachable SST, side-car and WAL objects kept only because a restore
    /// point window lease ([`crate::restore_point`]) covers their write time:
    /// a manifest version inside the window may reference them. This is the
    /// object-count side of the window's storage cost.
    pub restore_window_retained: usize,
    /// Bytes held by the objects in `restore_window_retained`.
    pub restore_window_bytes: u64,
    /// SST, side-car and WAL objects reclaimed through the superseded fast
    /// path: referenced by a manifest version this sweep retires, so they were
    /// once installed and cannot be an in-flight upload, and guarded only by
    /// [`SweepOptions::superseded_min_age`]. A subset of `orphans_found` +
    /// `wal_segments_reclaimed`. Populated in dry-run too.
    pub superseded_reclaimed: usize,
    /// Bytes held by the objects in `superseded_reclaimed`.
    pub superseded_bytes_freed: u64,
    /// Manifest versions retired by this sweep that it loaded to find the
    /// objects they referenced (the superseded fast path).
    pub retired_versions_loaded: usize,
    /// Manifest versions loaded to build the live set (current included).
    pub live_versions_loaded: usize,
    /// `true` when the live set was built from every manifest version in the
    /// restore point window instead of keeping window history by write time
    /// ([`SweepOptions::exact_window`]).
    pub exact_window: bool,
    /// Total bytes of every object listed under `sst/` (bodies and side-cars),
    /// before this sweep deleted anything.
    pub store_sst_bytes: u64,
    /// Total bytes of every object listed under `wal/`, before deletion.
    pub store_wal_bytes: u64,
    /// Total bytes of every object listed under `manifest/` (bodies, pointers
    /// and pin leases), before deletion.
    pub store_manifest_bytes: u64,
    /// Bytes of the listed `sst/` objects in the live set (referenced by a
    /// retained manifest version).
    pub live_sst_bytes: u64,
    /// Bytes of the listed WAL segments in the live set.
    pub live_wal_bytes: u64,
    /// Objects listed under `build/` (resumable index builds), before deletion.
    pub build_objects: usize,
    /// Bytes of the objects in `build_objects`.
    pub build_bytes: u64,
    /// Build jobs with a live lease and a checkpoint that still applies.
    pub build_jobs_live: usize,
    /// `build/` objects (and dead build leases) reclaimed this sweep (or that
    /// would be, in a dry run).
    pub build_objects_reclaimed: usize,
    /// Bytes held by the objects in `build_objects_reclaimed`.
    pub build_bytes_freed: u64,
    /// `sst/` objects kept only because a running index build's lease pins
    /// its basis version: at most one older copy of the node data, for as
    /// long as the build (or its lease TTL) lasts.
    pub build_basis_retained: usize,
    /// Bytes held by the objects in `build_basis_retained`.
    pub build_basis_retained_bytes: u64,
    /// Pin re-checks run between deletions ([`SweepOptions::pin_recheck_every`]),
    /// not counting the one before the first deletion.
    pub pin_rechecks: usize,
    /// Store-minus-local clock difference, in whole seconds, measured by the
    /// caller's clock probe ([`crate::clock_probe`]) before this pass; `None`
    /// when the caller ran none. Set by the caller, not by the sweep.
    pub clock_skew_secs: Option<i64>,
    /// Thinning ([`SweepOptions::thin`]): optional range accelerators of SSTs
    /// outside the live set, written inside the restore point window, that
    /// this pass found eligible (marked already or not). Zero when thinning
    /// is off. In a dry run this is the thinning pass's prediction.
    pub thin_candidates: usize,
    /// Bytes held by the objects in `thin_candidates`.
    pub thin_candidate_bytes: u64,
    /// Eligible accelerators this pass marked (a dry run: would mark) under
    /// `gc/marks/`: the ones no pending mark already held.
    pub thin_marked: usize,
    /// Marked accelerators this pass deleted, after their grace period and a
    /// re-check against this pass's live set and sibling rule.
    pub thin_deleted: usize,
    /// Bytes held by the objects in `thin_deleted`.
    pub thin_bytes_deleted: u64,
    /// Paths of marks past their grace that this pass did NOT delete because
    /// they are in the live set again (a lease, a build or a reader took
    /// their version since they were marked).
    pub thin_skipped_live: usize,
    /// Paths of marks past their grace that this pass deleted (a dry run:
    /// would delete), up to [`ThinOptions::max_deletes`].
    pub thin_due: usize,
    /// Marks under `gc/marks/` this pass read and honoured.
    pub thin_marks_pending: usize,
    /// Objects under `gc/marks/` this pass could not decode: kept and
    /// ignored (their paths are not deleted).
    pub thin_marks_corrupt: usize,
    /// Every object this pass classified, as counts and bytes per family,
    /// action and reason ([`SweepClass`]). Filled in dry runs too, so a dry
    /// run can be compared, family by family, with an offline classification
    /// of a bucket inventory. A pass stopped by a pin (`aborted_by_pin`)
    /// holds only what it classified before it stopped.
    pub classes: Vec<SweepClass>,
}

/// One row of [`JanitorReport::classes`]: how many objects of one family the
/// sweep kept or reclaimed for one reason, and their bytes.
///
/// Families (by object key, relative to the namespace prefix):
///
/// - `sst`: a canonical `sst/level<N>/<file>` object that is not an optional
///   accelerator: SST bodies and their mandatory side-cars (bloom, `.bin`
///   indexes, label index, CSR, vector and text bodies, and every `.pidx`
///   that is a primary index body);
/// - `sst_accelerator`: a canonical `sst/` object a reader can do without,
///   by name: `.nloc2`, `.nloc`, `.npp`, `.epidx`, and an `.eqidx_*` /
///   `.idx_*` `.pidx` whose sibling `.bin` is in the same listing (only then
///   is it the `paged` copy of that index). Reporting only: no deletion
///   depends on this split;
/// - `sst_other`: anything else under `sst/`, left alone;
/// - `wal`: `wal/<seq>.wal` segments (`wal_other`: anything else, left alone);
/// - `manifest_body`, `manifest_pointer`: `manifest/v<N>.json`,
///   `manifest/pointer/p<N>.json` (`manifest_other`: `current.json` and
///   anything else, left alone);
/// - `pin_lease`: `manifest/pins/*.json`;
/// - `build`: `build/` objects and dead build leases;
/// - `memtable_snapshot`: `memtable_snapshot.bin`.
///
/// Actions are `keep` and `reclaim` (deleted, or that a dry run would
/// delete). Reasons:
///
/// - keep: `live` (referenced by a retained version), `build_basis` (kept
///   only by a running index build's basis), `restore_window` (written since
///   the restore point window opened), `too_young` (under its age guard),
///   `retained` (a manifest version at or above the horizon),
///   `window_floor` (a manifest body at or above the window floor),
///   `point_pinned`, `advisory` (a pointer at or above `current.json`'s),
///   `in_flight` (younger than a compaction step running beside the pass),
///   `honoured` (an unexpired pin lease), `undecodable`, `live_job`,
///   `current` (a memtable snapshot current recovery uses), `unrecognised`;
/// - reclaim: `orphan` (never referenced by a version this pass loaded),
///   `superseded` (referenced only by a version this pass retires),
///   `retired` (a manifest version below every retained floor), `expired`
///   (a void pin lease), `dead_job`, `stale`.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct SweepClass {
    pub family: &'static str,
    pub action: &'static str,
    pub reason: &'static str,
    pub objects: u64,
    pub bytes: u64,
}

/// [`SweepClass::action`] values.
const KEEP: &str = "keep";
const RECLAIM: &str = "reclaim";

impl JanitorReport {
    /// Count one object in [`Self::classes`].
    fn tally(
        &mut self,
        family: &'static str,
        action: &'static str,
        reason: &'static str,
        bytes: u64,
    ) {
        match self
            .classes
            .iter_mut()
            .find(|c| c.family == family && c.action == action && c.reason == reason)
        {
            Some(class) => {
                class.objects += 1;
                class.bytes = class.bytes.saturating_add(bytes);
            }
            None => self.classes.push(SweepClass {
                family,
                action,
                reason,
                objects: 1,
                bytes,
            }),
        }
    }

    /// Objects and bytes in [`Self::classes`] with `action` (`"keep"` or
    /// `"reclaim"`), optionally of one family only.
    pub fn class_total(&self, action: &str, family: Option<&str>) -> (u64, u64) {
        self.classes
            .iter()
            .filter(|c| c.action == action && family.is_none_or(|f| c.family == f))
            .fold((0, 0), |(objects, bytes), c| {
                (objects + c.objects, bytes.saturating_add(c.bytes))
            })
    }

    /// Bytes of the SST and WAL objects in the live set.
    pub fn live_bytes(&self) -> u64 {
        self.live_sst_bytes.saturating_add(self.live_wal_bytes)
    }

    /// `true` when the sweep found anything worth an info log line.
    pub fn has_activity(&self) -> bool {
        self.orphans_found > 0
            || self.manifest_snapshots_reclaimed > 0
            || self.pointer_files_reclaimed > 0
            || self.wal_segments_reclaimed > 0
            || self.memtable_snapshots_reclaimed > 0
            || self.restore_window_retained > 0
            || self.build_objects_reclaimed > 0
            || self.build_basis_retained > 0
            || self.thin_candidates > 0
            || self.thin_deleted > 0
    }

    /// Undo one [`Self::tally`] (an object counted as kept that the thinning
    /// pass then deleted).
    fn untally(
        &mut self,
        family: &'static str,
        action: &'static str,
        reason: &'static str,
        bytes: u64,
    ) {
        if let Some(index) = self
            .classes
            .iter()
            .position(|c| c.family == family && c.action == action && c.reason == reason)
        {
            let class = &mut self.classes[index];
            class.objects = class.objects.saturating_sub(1);
            class.bytes = class.bytes.saturating_sub(bytes);
            if class.objects == 0 {
                self.classes.remove(index);
            }
        }
    }
}

/// Default for [`SweepOptions::superseded_min_age`].
pub const DEFAULT_SUPERSEDED_MIN_AGE: std::time::Duration = std::time::Duration::from_secs(3600);

/// How many manifest bodies a sweep reads at once while building its live
/// set or loading the versions it retires. Bounds memory to a few bodies.
const MANIFEST_LOAD_CONCURRENCY: usize = 8;

/// Parameters of [`sweep_orphans_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SweepOptions {
    /// Oldest manifest version any in-process reader is pinned to (RFC-027).
    pub retention_horizon: u64,
    /// Age an unreferenced object must reach before deletion when the sweep
    /// cannot prove it was ever installed: it may be an upload whose manifest
    /// CAS has not landed yet.
    pub min_age: std::time::Duration,
    /// Age guard for an object referenced by a manifest version this sweep
    /// retires (and by no retained one). Such an object was installed once,
    /// so it is not an in-flight upload; the guard is only a margin for
    /// readers outside this process that hold no retention pin. A retired
    /// version must also have been superseded (its successor committed) at
    /// least this long ago. Never longer than `min_age`.
    pub superseded_min_age: std::time::Duration,
    /// Expected deepest SST level (a diagnostics hint, not a bound).
    pub max_level: u32,
    /// `false` runs a dry run that only reports.
    pub delete: bool,
    /// Build the live set from EVERY manifest version in the restore point
    /// window (one body at a time) instead of keeping every object written
    /// since the window opened. Exact, so it also reclaims orphans written
    /// inside the window (failed uploads, abandoned compaction outputs);
    /// costs one manifest read per version in the window.
    pub exact_window: bool,
    /// The instant the pass judges ages and lease expiry against. `None`
    /// uses this process's clock. A writer passes the object store's time
    /// from its clock probe ([`crate::clock_probe`]): every `last_modified`
    /// the sweep compares is a store stamp, so a host clock that runs fast
    /// can neither age objects early nor void a running backup's lease.
    pub now: Option<chrono::DateTime<Utc>>,
    /// Re-check the retention pin leases after every this many deletions,
    /// and stop the pass when a lease the pass did not honour has landed
    /// below its horizon (a backup or clone that started mid-pass). The
    /// re-check before the first deletion always runs; `0` runs only that
    /// one (3.6.0 behaviour).
    pub pin_recheck_every: usize,
    /// Thin restore points: inside the restore point window, delete the
    /// optional range accelerators ([`crate::paths::AcceleratorKind`]) of
    /// SSTs outside the live set, through a mark that waits out
    /// [`ThinOptions::grace`]. `None` (the default) thins nothing.
    pub thin: Option<ThinOptions>,
    /// Stop deleting once this instant has passed (checked after every
    /// deletion), leaving the rest for the next pass (review rW1011-1: a
    /// sweep that runs between two compaction passes holds the maintenance
    /// gate, so its hold must be bounded). Stopping early is always safe:
    /// it only deletes less. `None` runs the pass to the end.
    pub deadline: Option<std::time::Instant>,
    /// Load at most this many retired manifest versions for the superseded
    /// fast path, the oldest first (`0` = all). With a `deadline`, no load
    /// starts past the middle of the budget either. What only the versions left
    /// out reference waits for a later pass, which loads them; a retired
    /// body that was not loaded is not reclaimed by this pass (it waits out
    /// `min_age`, as before). Fewer loads only ever delete less.
    pub max_retired_versions: usize,
    /// The pass runs beside compaction steps of this process that may be
    /// between reading their inputs and installing their outputs (see
    /// [`InFlightSteps`]). `None`: the caller excludes every such step for
    /// the whole pass (it holds the maintenance gate), as before 3.8.
    pub in_flight: Option<InFlightSteps>,
}

/// How many step basis versions [`InFlightSteps`] carries. A caller with
/// more steps in flight lowers [`SweepOptions::retention_horizon`] to the
/// basis of each one that does not fit, which keeps every version from it
/// to current (always safe, only slower).
pub const IN_FLIGHT_VERSIONS_MAX: usize = 8;

/// What a sweep that runs beside compaction steps keeps for them
/// ([`SweepOptions::in_flight`]).
///
/// The invariant (nothing a running or about-to-commit step reads or writes
/// is deleted):
///
/// - **Inputs.** A step reads only objects its basis manifest references.
///   Every basis version of a step in flight is kept like a point lease, but
///   in the live set: whatever it references stays, its manifest body stays,
///   and a basis version whose body is missing aborts the pass (nothing is
///   deleted). A step that takes its basis after the caller read the steps
///   takes it at or above the horizon, which the dense live set covers.
/// - **Outputs.** A step uploads only after it registered, so every
///   unreferenced `sst/` object younger than [`Self::min_age`] (the age of
///   the oldest step in flight when the pass fixed its clock, plus a margin
///   for clock skew) is kept, and is no thinning candidate. A step that
///   registers after the caller read the steps uploads after the pass's
///   clock, younger than the margin.
/// - **Index builds.** `build/` objects are left alone: a running build
///   writes chunks and checkpoints there from inside a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InFlightSteps {
    /// Unreferenced `sst/` objects younger than this are kept.
    pub min_age: std::time::Duration,
    versions: [u64; IN_FLIGHT_VERSIONS_MAX],
    len: u8,
}

impl InFlightSteps {
    /// No basis version yet; outputs younger than `min_age` are kept.
    pub fn new(min_age: std::time::Duration) -> Self {
        Self {
            min_age,
            versions: [0; IN_FLIGHT_VERSIONS_MAX],
            len: 0,
        }
    }

    /// Keep the closure of `version`. `false` when the set is full (the
    /// caller must then keep it another way, see [`IN_FLIGHT_VERSIONS_MAX`]).
    pub fn keep_version(&mut self, version: u64) -> bool {
        if self.versions().contains(&version) {
            return true;
        }
        let len = usize::from(self.len);
        if len == IN_FLIGHT_VERSIONS_MAX {
            return false;
        }
        self.versions[len] = version;
        self.len += 1;
        true
    }

    /// The basis versions kept.
    pub fn versions(&self) -> &[u64] {
        &self.versions[..usize::from(self.len)]
    }
}

/// Default for [`SweepOptions::pin_recheck_every`].
pub const DEFAULT_PIN_RECHECK_EVERY: usize = 1000;

/// Parameters of the thinning pass ([`SweepOptions::thin`]).
///
/// An accelerator is eligible when ALL of these hold in the current pass:
///
/// - its name is an optional accelerator ([`crate::paths::accelerator_kind`]:
///   `.nloc2`, `.nloc`, `.npp`, `.epidx`, or an `.idx_` / `.eqidx_` `.pidx`
///   whose `.bin` sibling is listed in the same level and not reclaimed by
///   this pass);
/// - it is outside the live set: no manifest version from the retention
///   horizon to current, no point lease (backup, export, clone, point-in-time
///   copy), no build lease's basis and no floor lease (follower, reader
///   session) references it;
/// - no manifest version this pass loaded names it as a mandatory file;
/// - it was written at or after the window opened (less `min_age`), and is at
///   least `min_age` old (an in-flight upload is younger).
///
/// An eligible path is first written to a create-only mark under
/// `gc/marks/`; a later pass deletes it once the mark is `grace` old and the
/// path is still eligible in that pass. A point-in-time copy of a version
/// whose accelerator is gone omits the accelerator's descriptor (the reader
/// falls back to the SST body), so every restore point stays exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinOptions {
    /// How long a path stays marked before a pass may delete it.
    pub grace: std::time::Duration,
    /// Most accelerators one pass deletes; the rest wait for the next pass.
    pub max_deletes: usize,
}

/// Default for [`ThinOptions::grace`].
pub const DEFAULT_THIN_GRACE: std::time::Duration = std::time::Duration::from_secs(3600);
/// Smallest [`ThinOptions::grace`] the server accepts.
pub const MIN_THIN_GRACE: std::time::Duration = std::time::Duration::from_secs(15 * 60);
/// Default for [`ThinOptions::max_deletes`].
pub const DEFAULT_MAX_THIN_DELETES: usize = 50_000;
/// The `rule` every thinning mark carries.
pub const THIN_MARK_RULE: &str = "thin-accelerator-v1";

impl Default for ThinOptions {
    fn default() -> Self {
        Self {
            grace: DEFAULT_THIN_GRACE,
            max_deletes: DEFAULT_MAX_THIN_DELETES,
        }
    }
}

/// One thinning mark (`gc/marks/<epoch>-<store ms>-<seq>.json`), written
/// with `PutMode::Create` and removed only by the thinning pass once every
/// path in it was handled.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ThinMark {
    /// [`THIN_MARK_RULE`]; a mark with another rule is not ours and is kept.
    pub rule: String,
    /// The restore point window's floor version when the mark was written.
    pub window_version: u64,
    /// The pass's retention horizon when the mark was written.
    pub horizon: u64,
    /// The store's time when the mark was written (unix seconds).
    pub created_unix: i64,
    /// Namespace-relative paths (`sst/level<N>/<file>`).
    pub paths: Vec<String>,
}

impl SweepOptions {
    /// The options [`sweep_orphans`] uses: superseded objects wait
    /// `min(min_age, DEFAULT_SUPERSEDED_MIN_AGE)`, window history is kept by
    /// write time.
    pub fn new(
        retention_horizon: u64,
        min_age: std::time::Duration,
        max_level: u32,
        delete: bool,
    ) -> Self {
        Self {
            retention_horizon,
            min_age,
            superseded_min_age: min_age.min(DEFAULT_SUPERSEDED_MIN_AGE),
            max_level,
            delete,
            exact_window: false,
            now: None,
            pin_recheck_every: DEFAULT_PIN_RECHECK_EVERY,
            thin: None,
            deadline: None,
            max_retired_versions: 0,
            in_flight: None,
        }
    }
}

/// Most deletions one concurrent batch runs when the pass has a deadline.
const DEADLINE_DELETE_BATCH: usize = 16;

/// Deletions a pass has decided on and not run yet (3.8 review rW1011-1).
/// A pass without a deadline runs each one as it is decided, one store
/// round trip after the other, as before. A pass with a deadline (a sweep
/// between two compaction passes) runs up to [`DEADLINE_DELETE_BATCH`] at
/// once, never past the next pin re-check, so its budget goes on deleting
/// rather than on waiting for one round trip after the other: measured one
/// at a time against a store 30 ms away, a 5 s budget deleted 30-70 objects.
#[derive(Default)]
struct QueuedDeletes {
    paths: Vec<object_store::path::Path>,
}

/// Run the queued SST deletions ([`QueuedDeletes::run`]) and count them.
/// `true` means the pass stops here (its deadline, or a pin re-check).
async fn run_sst_deletes(
    queued: &mut QueuedDeletes,
    store: &std::sync::Arc<dyn object_store::ObjectStore>,
    report: &mut JanitorReport,
    recheck: &mut PinRecheck<'_>,
) -> Result<bool> {
    let deleted = queued.run(store, false).await?;
    for location in &deleted {
        // 3.6: this process must not keep answering for an object it
        // deleted (its cached HEAD and remembered upload body).
        crate::range_cache::forget_create_only_head(store, location);
    }
    report.orphans_deleted += deleted.len();
    recheck.after_deletes(deleted.len(), report).await
}

impl QueuedDeletes {
    /// Whether the queued deletions must run before anything else is
    /// decided: one without a deadline, otherwise as many as fit before the
    /// next pin re-check, at most [`DEADLINE_DELETE_BATCH`].
    fn full(&self, recheck: &PinRecheck<'_>) -> bool {
        let limit = if recheck.deadline.is_some() {
            recheck.deletes_until_check()
        } else {
            1
        };
        self.paths.len() >= limit
    }

    /// Run the queued deletions (concurrently) and empty the queue. A
    /// `NotFound` counts as deleted when `missing_ok`. Returns what was
    /// deleted; the first other failure fails the pass, as one sequential
    /// deletion did.
    async fn run(
        &mut self,
        store: &std::sync::Arc<dyn object_store::ObjectStore>,
        missing_ok: bool,
    ) -> Result<Vec<object_store::path::Path>> {
        use futures::StreamExt;
        let batch = std::mem::take(&mut self.paths);
        if batch.len() <= 1 {
            let mut deleted = Vec::with_capacity(batch.len());
            for location in batch {
                match store.delete(&location).await {
                    Ok(()) => deleted.push(location),
                    Err(object_store::Error::NotFound { .. }) if missing_ok => {
                        deleted.push(location)
                    }
                    Err(other) => return Err(Error::ObjectStore(other)),
                }
            }
            return Ok(deleted);
        }
        let deleting = std::sync::Arc::clone(store);
        let results: Vec<(object_store::path::Path, object_store::Result<()>)> =
            futures::stream::iter(batch)
                .map(move |location| {
                    let store = std::sync::Arc::clone(&deleting);
                    async move {
                        let result = store.delete(&location).await;
                        (location, result)
                    }
                })
                .buffer_unordered(DEADLINE_DELETE_BATCH)
                .collect()
                .await;
        let mut deleted = Vec::with_capacity(results.len());
        let mut failed = None;
        for (location, result) in results {
            match result {
                Ok(()) => deleted.push(location),
                Err(object_store::Error::NotFound { .. }) if missing_ok => deleted.push(location),
                Err(other) => {
                    failed.get_or_insert(other);
                }
            }
        }
        match failed {
            Some(error) => Err(Error::ObjectStore(error)),
            None => Ok(deleted),
        }
    }
}

/// The pin re-check between deletions ([`SweepOptions::pin_recheck_every`]).
struct PinRecheck<'a> {
    store: &'a dyn object_store::ObjectStore,
    paths: &'a crate::paths::NamespacePaths,
    now_unix: i64,
    honoured: &'a std::collections::HashMap<String, crate::pin::PinLease>,
    horizon: u64,
    every: usize,
    since_last: usize,
    /// [`SweepOptions::deadline`] (only when the pass deletes).
    deadline: Option<std::time::Instant>,
}

impl PinRecheck<'_> {
    /// Count one deletion; every `every` deletions re-list the leases.
    /// `true` means a lease landed that this pass does not honour: stop.
    async fn after_delete(&mut self, report: &mut JanitorReport) -> Result<bool> {
        self.after_deletes(1, report).await
    }

    /// How many more deletions may run before the next re-check is due
    /// (`usize::MAX` when re-checks are off).
    fn deletes_until_check(&self) -> usize {
        if self.deadline.is_some() {
            // Batches stay small enough to stop near the deadline.
            return if self.every == 0 {
                DEADLINE_DELETE_BATCH
            } else {
                self.every
                    .saturating_sub(self.since_last)
                    .clamp(1, DEADLINE_DELETE_BATCH)
            };
        }
        if self.every == 0 {
            usize::MAX
        } else {
            self.every.saturating_sub(self.since_last).max(1)
        }
    }

    /// Count `n` deletions (a batch that ran concurrently); re-list the
    /// leases when the count reached `every`. `true` also when the pass's
    /// deadline has passed: the pass stops there.
    async fn after_deletes(&mut self, n: usize, report: &mut JanitorReport) -> Result<bool> {
        if n > 0
            && self
                .deadline
                .is_some_and(|deadline| std::time::Instant::now() >= deadline)
        {
            report.stopped_by_budget = true;
            return Ok(true);
        }
        if self.every == 0 || n == 0 {
            return Ok(false);
        }
        self.since_last += n;
        if self.since_last < self.every {
            return Ok(false);
        }
        self.since_last = 0;
        report.pin_rechecks += 1;
        let changed = pins_changed_below_horizon(
            self.store,
            self.paths,
            self.now_unix,
            self.honoured,
            self.horizon,
        )
        .await?;
        if changed {
            warn!(
                horizon = self.horizon,
                pin_rechecks = report.pin_rechecks,
                "retention pin arrived during deletion; stopping the pass"
            );
            report.aborted_by_pin = true;
        }
        Ok(changed)
    }
}

/// Every namespace-relative object path one SST descriptor references: the
/// body plus its bloom and every side-car. This is the per-descriptor half of
/// the sweep's live set, shared with callers that need to know what a
/// manifest (or a prepared compaction) points at.
pub fn descriptor_object_paths(desc: &crate::manifest::SstDescriptor) -> Vec<String> {
    let mut out = Vec::with_capacity(4);
    out.push(desc.path.clone());
    if let Some(b) = &desc.bloom {
        out.push(b.path.clone());
    }
    // Side-car bodies live in the same `sst/level{N}/` prefix the sweep
    // scans, so they must be marked live too — otherwise the sweep deletes
    // unique/equality/label-index side-cars a retained manifest still
    // references, breaking point lookups and (with the typed-column layout)
    // label scans.
    for u in &desc.unique_property_indices {
        out.push(u.path.clone());
        if let Some(paged) = &u.paged {
            out.push(paged.path.clone());
        }
    }
    for e in &desc.equality_property_indices {
        out.push(e.path.clone());
        if let Some(paged) = &e.paged {
            out.push(paged.path.clone());
        }
    }
    for c in &desc.composite_equality_indices {
        out.push(c.path.clone());
        if let Some(paged) = &c.paged {
            out.push(paged.path.clone());
        }
    }
    if let Some(li) = &desc.label_index {
        out.push(li.path.clone());
    }
    if let Some(locator) = &desc.node_locator {
        out.push(locator.path.clone());
        if let Some(properties) = &locator.property_pages {
            out.push(properties.path.clone());
        }
    }
    if let Some(point) = crate::manifest::edge_point_sidecar_path(desc) {
        out.push(point);
    }
    out
}

/// The paths of `descriptor_object_paths(desc)` that a reader, a backup and a
/// point-in-time copy cannot do without: the body, the bloom, every primary
/// index body (`path` of a unique, equality or composite index, whatever its
/// format) and the label index. Everything else the descriptor names (a
/// `paged` copy, the node locator and its property pages, the edge point
/// index) is an optional accelerator, which `copy_snapshot_pinned` copies only
/// when present.
pub fn descriptor_mandatory_paths(desc: &crate::manifest::SstDescriptor) -> Vec<String> {
    let mut out = Vec::with_capacity(4);
    out.push(desc.path.clone());
    if let Some(b) = &desc.bloom {
        out.push(b.path.clone());
    }
    out.extend(desc.unique_property_indices.iter().map(|u| u.path.clone()));
    out.extend(
        desc.equality_property_indices
            .iter()
            .map(|e| e.path.clone()),
    );
    out.extend(
        desc.composite_equality_indices
            .iter()
            .map(|c| c.path.clone()),
    );
    if let Some(li) = &desc.label_index {
        out.push(li.path.clone());
    }
    out
}

/// Every namespace-relative `sst/` object path `manifest` references.
pub fn manifest_object_paths(manifest: &crate::manifest::Manifest) -> HashSet<String> {
    manifest
        .ssts
        .iter()
        .flat_map(descriptor_object_paths)
        .collect()
}

/// The objects a set of manifest versions references: `sst/` paths
/// (namespace-relative) and WAL segment seqs.
#[derive(Debug, Default)]
struct ObjectSet {
    paths: HashSet<String>,
    wal: HashSet<u64>,
    /// Deepest SST level any marked version occupies.
    max_level: u32,
    /// With `track_mandatory`, every path a marked version names as a
    /// mandatory file ([`descriptor_mandatory_paths`]).
    mandatory: HashSet<String>,
    track_mandatory: bool,
}

impl ObjectSet {
    fn mark(&mut self, manifest: &crate::manifest::Manifest) {
        for seg in &manifest.wal_segments {
            self.wal.insert(seg.seq);
        }
        for desc in &manifest.ssts {
            self.max_level = self.max_level.max(desc.level.as_u32());
            for path in descriptor_object_paths(desc) {
                self.paths.insert(path);
            }
            if self.track_mandatory {
                self.mandatory.extend(descriptor_mandatory_paths(desc));
            }
        }
    }

    fn contains(&self, path: &str) -> bool {
        self.paths.contains(path)
    }

    /// Mark what `manifest` references and neither `live` nor `window`
    /// does.
    fn mark_outside(
        &mut self,
        manifest: &crate::manifest::Manifest,
        live: &ObjectSet,
        window: &ObjectSet,
    ) {
        for seg in &manifest.wal_segments {
            if !live.wal.contains(&seg.seq) && !window.wal.contains(&seg.seq) {
                self.wal.insert(seg.seq);
            }
        }
        for desc in &manifest.ssts {
            for path in descriptor_object_paths(desc) {
                if !live.paths.contains(&path) && !window.paths.contains(&path) {
                    self.paths.insert(path);
                }
            }
        }
    }
}

/// The restore point window a sweep honours: the oldest window lease's floor
/// version and the instant it opened.
#[derive(Debug, Clone, Copy)]
struct RestoreWindow {
    version: u64,
    since: chrono::DateTime<Utc>,
}

/// The pre-delete re-check in [`sweep_orphans`]: `true` when an unexpired
/// lease now asks for more than the sweep honoured when it listed the pins —
/// a lease it never saw, or one rewritten to an older version or an earlier
/// window — and that request reaches below the dense `horizon` (everything
/// at or above it is in the live set whatever the lease's scope). Read-only:
/// no reclaim, no report side effects.
async fn pins_changed_below_horizon(
    store: &dyn object_store::ObjectStore,
    paths: &crate::paths::NamespacePaths,
    now_unix: i64,
    honoured: &std::collections::HashMap<String, crate::pin::PinLease>,
    horizon: u64,
) -> Result<bool> {
    use crate::pin::PinScope;
    let mut pins = store.list(Some(&paths.pins_dir()));
    while let Some(meta) = pins.try_next().await.map_err(Error::ObjectStore)? {
        let body = match store.get(&meta.location).await {
            Ok(res) => res.bytes().await.map_err(Error::ObjectStore)?,
            Err(object_store::Error::NotFound { .. }) => continue,
            Err(other) => return Err(Error::ObjectStore(other)),
        };
        let Ok(lease) = serde_json::from_slice::<crate::pin::PinLease>(&body) else {
            continue;
        };
        if lease.expires_at_unix < now_unix || lease.version >= horizon {
            continue;
        }
        let covered = match honoured.get(meta.location.as_ref()) {
            None => false,
            Some(seen) => match (seen.scope, lease.scope) {
                (PinScope::Floor, _) => seen.version <= lease.version,
                (PinScope::Point, PinScope::Point) => seen.version == lease.version,
                (PinScope::Window { since: a }, PinScope::Window { since: b }) => {
                    seen.version <= lease.version && a <= b
                }
                _ => false,
            },
        };
        if !covered {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Scan every canonical numeric level discovered below `sst/` for objects not
/// referenced by the current manifest and (when `delete = true`) remove the
/// ones older than `min_age`, then reclaim manifest snapshots retired below
/// the retention horizon. `max_level` is retained as an expected-level hint
/// for diagnostics; deeper levels are still scanned because a failed
/// compaction CAS can leave output beyond the manifest high-water mark. See
/// module docs for the safety reasoning.
///
/// The function loads the manifest **once** at the start of the sweep.
/// If a writer commits a fresh manifest while we are listing objects, any
/// SSTs that became newly-referenced after our load are still treated as
/// orphans here — but the `min_age` window protects them from deletion as
/// long as the operator picks a sensible value.
///
/// Retention pin leases (`manifest/pins/`, [`crate::pin`]) are listed once
/// at the start too: every unexpired lease lowers the horizon to its pinned
/// version for this whole sweep, expired leases are reclaimed. A lease
/// written *after* that listing is not seen until the next sweep, which is
/// why pin holders must re-check their pinned root after acquiring.
#[instrument(
 skip(manifest_store),
 fields(
 namespace = %manifest_store.paths().namespace(),
 retention_horizon,
 min_age_secs = min_age.as_secs(),
 delete,
 max_level,
 )
)]
pub async fn sweep_orphans(
    manifest_store: &ManifestStore,
    retention_horizon: u64,
    min_age: std::time::Duration,
    max_level: u32,
    delete: bool,
) -> Result<JanitorReport> {
    sweep_orphans_with(
        manifest_store,
        SweepOptions::new(retention_horizon, min_age, max_level, delete),
    )
    .await
}

/// Load manifest versions `versions` (at most [`MANIFEST_LOAD_CONCURRENCY`]
/// bodies in flight) and hand each to `visit` in version order. A version
/// that is gone is passed as `None`; any other error aborts.
async fn for_each_manifest_version(
    manifest_store: &ManifestStore,
    versions: impl IntoIterator<Item = u64>,
    mut visit: impl FnMut(u64, Option<&crate::manifest::Manifest>) -> Result<()>,
) -> Result<()> {
    use futures::StreamExt;
    let mut loads = futures::stream::iter(versions)
        .map(|version| async move {
            match manifest_store.load_manifest_at(version).await {
                Ok(manifest) => Ok((version, Some(manifest))),
                Err(Error::ObjectStore(object_store::Error::NotFound { .. })) => {
                    Ok((version, None))
                }
                Err(e) => Err(e),
            }
        })
        .buffered(MANIFEST_LOAD_CONCURRENCY);
    while let Some(loaded) = loads.next().await {
        let (version, manifest) = loaded?;
        visit(version, manifest.as_ref())?;
    }
    Ok(())
}

/// Parse a `manifest/` object name: `v{16-hex}.json` bodies and
/// `p{16-hex}.json` pointers, as `(is_pointer, version)`.
fn parse_manifest_object(location: &object_store::path::Path) -> Option<(bool, u64)> {
    let filename = location.filename()?;
    filename
        .strip_prefix('v')
        .map(|rest| (false, rest))
        .or_else(|| filename.strip_prefix('p').map(|rest| (true, rest)))
        .and_then(|(is_pointer, rest)| rest.strip_suffix(".json").map(|h| (is_pointer, h)))
        .and_then(|(is_pointer, hex)| u64::from_str_radix(hex, 16).ok().map(|v| (is_pointer, v)))
}

/// [`sweep_orphans`] with every knob exposed (see [`SweepOptions`]).
///
/// On top of the retention-horizon sweep this adds two things:
///
/// - **The superseded fast path.** Every manifest version below the retained
///   floor whose successor committed at least `superseded_min_age` ago is
///   loaded, and the objects it references that no retained version
///   references are reclaimed after that short grace instead of `min_age`:
///   they were installed once, so they cannot be an upload whose manifest
///   CAS is still in flight. Objects go first, then the retired manifest
///   bodies, so an interrupted sweep never forgets what a version held.
/// - **The exact restore window** (`exact_window`). The live set is the union
///   of every manifest version in the restore point window instead of "every
///   object written since the window opened", so garbage written inside the
///   window (failed uploads, abandoned compaction outputs) is reclaimed after
///   `min_age`. If any version inside the window is missing the sweep cannot
///   prove the window's closure and falls back to keeping by write time.
#[instrument(
 skip(manifest_store),
 fields(
 namespace = %manifest_store.paths().namespace(),
 retention_horizon = opts.retention_horizon,
 min_age_secs = opts.min_age.as_secs(),
 superseded_min_age_secs = opts.superseded_min_age.as_secs(),
 exact_window = opts.exact_window,
 delete = opts.delete,
 )
)]
pub async fn sweep_orphans_with(
    manifest_store: &ManifestStore,
    opts: SweepOptions,
) -> Result<JanitorReport> {
    let SweepOptions {
        retention_horizon,
        min_age,
        max_level,
        delete,
        ..
    } = opts;
    let superseded_min_age = opts.superseded_min_age.min(min_age);
    let current = manifest_store.load_current().await?;
    let current_version = current.manifest.version;

    let pass_start = std::time::Instant::now();
    let store = manifest_store.store().clone();
    let paths = manifest_store.paths();
    let mut report = JanitorReport::default();
    let min_age_secs = min_age.as_secs() as i64;
    let superseded_secs = superseded_min_age.as_secs() as i64;
    // The store's time when the caller probed it (see `SweepOptions::now`).
    let now = opts.now.unwrap_or_else(Utc::now);

    // Retention pin leases (see `crate::pin`): cross-process readers — a
    // running backup, the restore point window — that the in-process horizon
    // cannot see. Listed BEFORE anything is classified or deleted, so every
    // unexpired lease is honoured, for its scope, for the whole sweep: a
    // floor lowers the horizon, a point keeps one version, a window keeps
    // history by write time (see `PinScope`). An expired lease is void (its holder
    // crashed or stalled past the TTL): ignored for the horizon and deleted,
    // so a dead holder cannot pin the namespace forever. An undecodable body
    // under the prefix is not ours to judge — it names no version, so it pins
    // nothing, and it is left alone.
    let mut pin_floor = u64::MAX;
    // Point leases: versions kept on their own, whatever the horizon.
    let mut point_versions: std::collections::BTreeSet<u64> = Default::default();
    // The restore point window (the oldest, if several holders wrote one).
    let mut window: Option<RestoreWindow> = None;
    // Every lease honoured, by path, for the pre-delete re-check.
    let mut honoured: std::collections::HashMap<String, crate::pin::PinLease> = Default::default();
    // Build leases (`build-<job>.json`), with their write times, for step 7.
    let mut build_leases: std::collections::HashMap<String, chrono::DateTime<Utc>> =
        Default::default();
    let mut build_versions: std::collections::BTreeSet<u64> = Default::default();
    let now_unix = now.timestamp();
    let mut pins = store.list(Some(&paths.pins_dir()));
    while let Some(meta) = pins.try_next().await.map_err(Error::ObjectStore)? {
        let body = match store.get(&meta.location).await {
            Ok(res) => res.bytes().await.map_err(Error::ObjectStore)?,
            // Raced a holder's release between LIST and GET: the pin is gone.
            Err(object_store::Error::NotFound { .. }) => continue,
            Err(other) => return Err(Error::ObjectStore(other)),
        };
        let Ok(lease) = serde_json::from_slice::<crate::pin::PinLease>(&body) else {
            debug!(path = %meta.location, "undecodable pin lease; leaving it alone");
            report.tally("pin_lease", KEEP, "undecodable", meta.size);
            continue;
        };
        if lease.expires_at_unix < now_unix {
            report.expired_pins_reclaimed += 1;
            report.tally("pin_lease", RECLAIM, "expired", meta.size);
            if delete {
                store
                    .delete(&meta.location)
                    .await
                    .map_err(Error::ObjectStore)?;
            }
            continue;
        }
        report.pins_honoured += 1;
        report.tally("pin_lease", KEEP, "honoured", meta.size);
        if let Some(job) = meta
            .location
            .filename()
            .and_then(|name| name.strip_prefix(crate::paths::BUILD_PIN_PREFIX))
            .and_then(|name| name.strip_suffix(".json"))
        {
            build_leases.insert(job.to_owned(), meta.last_modified);
            if lease.scope == crate::pin::PinScope::Point {
                build_versions.insert(lease.version);
            }
        }
        match lease.scope {
            crate::pin::PinScope::Floor => pin_floor = pin_floor.min(lease.version),
            crate::pin::PinScope::Point => {
                point_versions.insert(lease.version);
            }
            crate::pin::PinScope::Window { since } => {
                window = Some(match window {
                    None => RestoreWindow {
                        version: lease.version,
                        since,
                    },
                    Some(w) => RestoreWindow {
                        version: w.version.min(lease.version),
                        since: w.since.min(since),
                    },
                });
            }
        }
        honoured.insert(meta.location.as_ref().to_string(), lease);
    }

    // The advisory `current.json` may lag the newest pointer (a commit
    // defers its PUT, see `ManifestStore::cas_pointer_deferring_advisory`).
    // When a LIST of the pointer family comes back stale and empty, the
    // reader starts its forward probe from the version the advisory names,
    // so that pointer and every one above it must stay. Read it once, before
    // anything is deleted; a newer advisory only raises the version.
    let advisory_floor = match store.get(&paths.current_pointer()).await {
        Ok(res) => {
            let body = res.bytes().await.map_err(Error::ObjectStore)?;
            serde_json::from_slice::<crate::manifest::ManifestPointer>(&body)
                .ok()
                .map(|pointer| pointer.version)
        }
        Err(object_store::Error::NotFound { .. }) => None,
        Err(other) => return Err(Error::ObjectStore(other)),
    };

    // Basis versions of the compaction steps running beside this pass
    // (`SweepOptions::in_flight`): kept like point leases (body included),
    // but in the live set, and one that is missing aborts the pass.
    let step_versions: std::collections::BTreeSet<u64> = opts
        .in_flight
        .map(|steps| {
            steps
                .versions()
                .iter()
                .copied()
                .filter(|version| *version < current_version)
                .collect()
        })
        .unwrap_or_default();
    point_versions.extend(step_versions.iter().copied());

    // The horizon is the oldest manifest version any live reader is pinned
    // to: the in-process reader horizon (RFC-027) unioned with every
    // unexpired pin lease. Clamp defensively to the current version.
    let horizon = retention_horizon.min(pin_floor).min(current_version);
    // Manifest bodies at or above this version are kept: the dense horizon,
    // or the restore point window's floor when it reaches further back.
    let body_floor = window.map_or(horizon, |w| horizon.min(w.version));
    // Versions at or above this floor are retained for in-process readers and
    // must load; versions below it are retained only because of a pin lease
    // and may already have been reclaimed before the lease existed (the pin
    // holder re-checks its own root and fails loudly in that case).
    let strict_floor = retention_horizon.min(current_version);

    // List `manifest/` once: the store accounting, the retired bodies the
    // superseded fast path loads, and their successors' commit times.
    let mut manifest_objects: Vec<object_store::ObjectMeta> = Vec::new();
    let mut body_modified: std::collections::BTreeMap<u64, chrono::DateTime<Utc>> =
        Default::default();
    let mut manifest_listing = store.list(Some(&paths.manifest_dir()));
    while let Some(meta) = manifest_listing
        .try_next()
        .await
        .map_err(Error::ObjectStore)?
    {
        report.store_manifest_bytes = report.store_manifest_bytes.saturating_add(meta.size);
        if meta.location.as_ref().contains("/pins/") {
            continue;
        }
        if let Some((false, version)) = parse_manifest_object(&meta.location) {
            body_modified.insert(version, meta.last_modified);
        }
        manifest_objects.push(meta);
    }

    // Build the live object set from the union of every retained manifest
    // version from the horizon to current (inclusive). A reader pinned at
    // `horizon` still needs every object that version references, so none of
    // them can be swept; an object only an older version referenced (a
    // compaction input merged away before the horizon, say) drops out of the
    // set and becomes reclaimable. This is what makes deletion safe by
    // construction rather than by a wall-clock guess. The set also unions the
    // WAL seqs of those versions: recovery replays exactly the `wal_segments`
    // list of the manifest it is handed, so that union is the complete read
    // surface of the `wal/` prefix.
    let mut live = ObjectSet::default();
    // What only the restore point window's versions reference (its floor
    // version below the horizon, and in exact mode every version of it): kept
    // like the live set by every rule of this sweep, but a version in it is
    // only ever read by a point-in-time copy, which tolerates a missing
    // accelerator ([`SweepOptions::thin`]).
    let mut window_set = ObjectSet {
        track_mandatory: true,
        ..ObjectSet::default()
    };
    live.mark(&current.manifest);
    report.live_versions_loaded += 1;
    // 3.8 W10: a manifest body above the current pointer is a commit whose
    // pointer is not created yet: a body-acknowledged commit (acknowledged,
    // its pointer owed or left to the next claim's repair, see
    // `crate::commit_ack`) or one whose pointer CAS is in flight. Whatever
    // their age, everything such a body references is kept, so the repair
    // that publishes it never finds its WAL segment swept. Bodies above
    // current are transient (the next commit or claim publishes or deletes
    // them), so this costs nothing in steady state.
    for &version in body_modified.keys().filter(|v| **v > current_version) {
        let path = paths.manifest_version(version);
        let body = match store.get(&path).await {
            Ok(got) => got.bytes().await.map_err(Error::ObjectStore)?,
            // Deleted by a claim's repair since the listing.
            Err(object_store::Error::NotFound { .. }) => continue,
            Err(error) => return Err(Error::ObjectStore(error)),
        };
        match serde_json::from_slice::<crate::manifest::Manifest>(&body) {
            Ok(unpublished) => {
                debug!(
                    version,
                    "keeping what an unpublished manifest body references"
                );
                live.mark(&unpublished);
            }
            // Not a manifest: no protocol writer made it, nothing to keep.
            Err(error) => debug!(version, error = %error, "unparsable manifest body above current"),
        }
    }
    for_each_manifest_version(
        manifest_store,
        horizon..current_version,
        |version, manifest| match manifest {
            Some(manifest) => {
                live.mark(manifest);
                report.live_versions_loaded += 1;
                Ok(())
            }
            // A version retained only by a pin lease can predate the lease's
            // own visibility and be gone already (the holder detects that
            // itself). It references nothing we could keep alive, so skip
            // it; a missing version at or above the strict floor is a real
            // inconsistency and still aborts the sweep.
            None if version < strict_floor && !step_versions.contains(&version) => {
                debug!(
                    version,
                    "pin-retained manifest version already reclaimed; skipping"
                );
                Ok(())
            }
            None => Err(Error::invariant(format!(
                "retained manifest version {version} is missing"
            ))),
        },
    )
    .await?;
    // Versions kept on their own below the dense horizon: point leases (a
    // backup of an older restore point) and the restore point window's floor
    // version, whose closure holds every object older than the window that
    // its versions still reference. Like any version below the strict floor,
    // one that is already gone is skipped (its holder re-checks its root).
    let extra_versions: std::collections::BTreeSet<u64> = point_versions
        .iter()
        .copied()
        .filter(|v| !build_versions.contains(v))
        .chain(window.map(|w| w.version))
        .filter(|v| *v < horizon)
        .collect();
    for_each_manifest_version(
        manifest_store,
        extra_versions.iter().copied(),
        |version, manifest| {
            match manifest {
                Some(manifest) => {
                    // The window's floor goes to `window_set` unless a point
                    // lease (a copy that is reading it) holds it too.
                    if window.is_some_and(|w| w.version == version)
                        && !point_versions.contains(&version)
                    {
                        window_set.mark(manifest);
                    } else {
                        live.mark(manifest);
                    }
                    report.live_versions_loaded += 1;
                }
                // A compaction step is reading this version: its body must
                // still be there, or the pass cannot know what it reads.
                None if step_versions.contains(&version) => {
                    return Err(Error::invariant(format!(
                        "manifest version {version} of a compaction step in flight is missing"
                    )));
                }
                None => debug!(
                    version,
                    "point/window-pinned manifest version already reclaimed; skipping"
                ),
            }
            if step_versions.contains(&version) {
                report.in_flight_versions_kept += 1;
            }
            Ok(())
        },
    )
    .await?;

    // Basis versions of running index builds (point leases named
    // `build-<job>`): kept like any point lease, and what only they keep is
    // reported as the cost of resumable builds.
    let mut build_only = ObjectSet::default();
    for_each_manifest_version(
        manifest_store,
        build_versions
            .iter()
            .copied()
            .filter(|v| *v < horizon && !extra_versions.contains(v)),
        |version, manifest| {
            match manifest {
                Some(manifest) => {
                    build_only.mark_outside(manifest, &live, &window_set);
                    live.mark(manifest);
                    report.live_versions_loaded += 1;
                }
                None => debug!(
                    version,
                    "build-pinned manifest version already reclaimed; skipping"
                ),
            }
            Ok(())
        },
    )
    .await?;

    // The exact window: every version strictly between the window's floor and
    // the horizon joins the live set, so the window keeps exactly what its
    // versions reference. One that is missing leaves the window's closure
    // unproven; keep history by write time instead (the default mode).
    let mut exact = opts.exact_window;
    if let Some(w) = window.filter(|_| opts.exact_window) {
        let mut missing = 0usize;
        for_each_manifest_version(
            manifest_store,
            w.version.saturating_add(1)..horizon,
            |_, manifest| {
                match manifest {
                    Some(manifest) => {
                        window_set.mark(manifest);
                        report.live_versions_loaded += 1;
                    }
                    None => missing += 1,
                }
                Ok(())
            },
        )
        .await?;
        if missing > 0 {
            warn!(
                missing,
                window_floor = w.version,
                horizon,
                "restore point window has missing manifest versions; keeping window history by write time"
            );
            exact = false;
        }
    }
    report.exact_window = exact;
    // Objects written at or after this instant are kept for the window: a
    // version inside it may reference them (see `PinScope::Window`).
    let window_keep_since = window.filter(|_| !exact).map(|w| {
        chrono::Duration::from_std(min_age)
            .ok()
            .and_then(|margin| w.since.checked_sub_signed(margin))
            .unwrap_or(chrono::DateTime::<Utc>::MIN_UTC)
    });

    // The superseded fast path: retired versions (below every retained floor
    // and not point-pinned) whose successor committed at least
    // `superseded_min_age` ago. A successor that is already gone was itself
    // retired, so it committed even earlier.
    let superseded_cutoff = now - chrono::Duration::seconds(superseded_secs);
    let fast_candidates: Vec<u64> = body_modified
        .keys()
        .copied()
        .filter(|version| *version < body_floor && !point_versions.contains(version))
        .filter(|version| match body_modified.get(&(version + 1)) {
            Some(successor) => *successor <= superseded_cutoff,
            None => version + 1 < body_floor,
        })
        .collect();
    // The oldest first (`body_modified` is ordered by version).
    let fast_versions =
        &fast_candidates[..fast_candidates
            .len()
            .min(if opts.max_retired_versions == 0 {
                usize::MAX
            } else {
                opts.max_retired_versions
            })];
    // A pass with a deadline starts no further load past the middle of its
    // budget, so the other half is left for deleting what it found.
    let load_by = opts
        .deadline
        .map(|deadline| pass_start + deadline.saturating_duration_since(pass_start) / 2);
    let mut versions_visited = 0usize;
    let mut superseded = ObjectSet::default();
    let mut fast_retired: HashSet<u64> = HashSet::new();
    for_each_manifest_version(
        manifest_store,
        // The oldest one always loads, so every pass makes progress.
        fast_versions
            .iter()
            .copied()
            .enumerate()
            .take_while(|(i, _)| *i == 0 || load_by.is_none_or(|by| std::time::Instant::now() < by))
            .map(|(_, version)| version),
        |version, manifest| {
            versions_visited += 1;
            if let Some(manifest) = manifest {
                superseded.mark_outside(manifest, &live, &window_set);
                fast_retired.insert(version);
                report.retired_versions_loaded += 1;
            }
            Ok(())
        },
    )
    .await?;
    // Retired versions left for a later pass: with a deadline, that pass
    // comes at the next tick (see `JanitorReport::stopped_by_budget`).
    if delete && opts.deadline.is_some() && versions_visited < fast_candidates.len() {
        report.stopped_by_budget = true;
    }

    let ns_prefix = paths.namespace_prefix();
    let ns_prefix_str = ns_prefix.as_ref();

    let expected_max_level = max_level.max(live.max_level).max(window_set.max_level);
    // Thinning runs only inside a restore point window: without one, history
    // outside the live set is not kept at all. Its write-time bound is the
    // window's own (`window_keep_since`), in exact mode too.
    // Not beside compaction steps: a running step's outputs are no
    // candidates, and the marks are left to a pass that excludes steps.
    let thin = opts
        .thin
        .filter(|_| window.is_some() && opts.in_flight.is_none());
    let thin_since = window.map(|w| {
        chrono::Duration::from_std(min_age)
            .ok()
            .and_then(|margin| w.since.checked_sub_signed(margin))
            .unwrap_or(chrono::DateTime::<Utc>::MIN_UTC)
    });
    // Pre-delete pin re-check (defense in depth): a lease that landed while
    // the live set was being built pins a version this sweep's horizon does
    // not honour — deleting now would race the new holder's copy. Abort the
    // pass instead; the next tick recomputes with the lease in view. The
    // holder's own post-acquire root verification covers the (now much
    // smaller) residual window between this check and the deletes below.
    if delete
        && pins_changed_below_horizon(store.as_ref(), paths, now_unix, &honoured, horizon).await?
    {
        warn!(
            horizon,
            "retention pin arrived mid-sweep; skipping deletions this pass"
        );
        report.aborted_by_pin = true;
        return Ok(report);
    }
    // The same re-check every `pin_recheck_every` deletions: a long pass
    // (tens of thousands of deletes) must not run on past a lease that a
    // backup, clone or point-in-time copy took after the check above.
    let mut recheck = PinRecheck {
        store: store.as_ref(),
        paths,
        now_unix,
        honoured: &honoured,
        horizon,
        every: if delete { opts.pin_recheck_every } else { 0 },
        since_last: 0,
        deadline: opts.deadline.filter(|_| delete),
    };

    // How one unreferenced object is classified.
    enum Verdict {
        Retain,
        TooYoung,
        InFlight,
        Reclaim { superseded: bool },
    }
    // Rounded up: an object exactly as old as the oldest step is kept.
    let in_flight_secs = opts.in_flight.map(|steps| {
        let secs = steps.min_age.as_secs();
        i64::try_from(secs).unwrap_or(i64::MAX).saturating_add(1)
    });
    // `step_output`: an `sst/` object, the only family a compaction step
    // writes outside `build/`.
    let classify = |last_modified: chrono::DateTime<Utc>, superseded: bool, step_output: bool| {
        // A running step's output: never referenced by a version this pass
        // loaded (an input it reads is in the live set), and written after
        // the oldest step in flight started.
        if step_output
            && !superseded
            && in_flight_secs.is_some_and(|secs| (now - last_modified).num_seconds() < secs)
        {
            return Verdict::InFlight;
        }
        if window_keep_since.is_some_and(|since| last_modified >= since) {
            return Verdict::Retain;
        }
        let age_secs = (now - last_modified).num_seconds();
        if superseded && age_secs >= superseded_secs {
            return Verdict::Reclaim { superseded: true };
        }
        if age_secs < min_age_secs {
            return Verdict::TooYoung;
        }
        Verdict::Reclaim { superseded }
    };

    // One recursive LIST discovers numeric levels that no retained manifest
    // references. Listing `0..=expected_max_level` cannot see a level N+1
    // output stranded when compaction loses its install CAS.
    let sst_root = object_store::path::Path::from(format!("{ns_prefix_str}/sst"));
    // For the report only: `.bin` names seen, and `.pidx` index objects
    // whose family waits for them (see `crate::paths::accelerator_name`).
    let mut sst_bins: HashSet<String> = HashSet::new();
    // `.bin` names this pass reclaims (or, dry run, would): never a sibling
    // that makes a `.pidx` optional.
    let mut reclaimed_bins: HashSet<String> = HashSet::new();
    let mut pending_pidx: Vec<(String, &'static str, &'static str, u64)> = Vec::new();
    // Thinning candidates before the sibling rule is settled.
    let mut thin_pending: Vec<ThinCandidate> = Vec::new();
    let mut queued = QueuedDeletes::default();
    let mut sst_objects = store.list(Some(&sst_root));
    while let Some(meta) = sst_objects.try_next().await.map_err(Error::ObjectStore)? {
        report.store_sst_bytes = report.store_sst_bytes.saturating_add(meta.size);
        let absolute = meta.location.as_ref();
        // Convert to namespace-relative form so the comparison matches what's
        // stored in `SstDescriptor::path`.
        let Some(relative) = absolute
            .strip_prefix(ns_prefix_str)
            .and_then(|s| s.strip_prefix('/'))
        else {
            debug!(path = %absolute, "list returned object outside namespace prefix; skipping");
            report.tally("sst_other", KEEP, "unrecognised", meta.size);
            continue;
        };
        let Some((level, file_name)) = relative
            .strip_prefix("sst/level")
            .and_then(|rest| rest.split_once('/'))
            .and_then(|(raw_level, file_name)| {
                raw_level
                    .parse::<u32>()
                    .ok()
                    .map(|level| (level, file_name))
            })
        else {
            debug!(path = %absolute, "non-canonical object below sst prefix; leaving it alone");
            report.tally("sst_other", KEEP, "unrecognised", meta.size);
            continue;
        };
        if file_name.is_empty() || file_name.contains('/') {
            debug!(path = %absolute, "nested/non-canonical SST object; leaving it alone");
            report.tally("sst_other", KEEP, "unrecognised", meta.size);
            continue;
        }
        // The report's family: an accelerator by name, or an index `.pidx`
        // whose family its sibling `.bin` decides once the listing is done.
        let name_class = crate::paths::accelerator_name(file_name);
        let pidx_stem = match name_class {
            crate::paths::AcceleratorName::NeedsSibling(stem) => Some(stem),
            _ => None,
        };
        if file_name.ends_with(".bin") {
            sst_bins.insert(format!("{level}/{file_name}"));
        }
        let family = if matches!(name_class, crate::paths::AcceleratorName::Accelerator(_)) {
            "sst_accelerator"
        } else {
            "sst"
        };
        let mut tally = |report: &mut JanitorReport, action: &'static str, reason: &'static str| {
            match pidx_stem {
                Some(stem) => {
                    pending_pidx.push((format!("{level}/{stem}.bin"), action, reason, meta.size))
                }
                None => report.tally(family, action, reason, meta.size),
            }
        };
        // A thinning candidate by everything but the sibling rule: an
        // accelerator by name, written inside the window, past `min_age`.
        let thin_candidate = |origin: ThinOrigin| -> Option<ThinCandidate> {
            thin?;
            if matches!(name_class, crate::paths::AcceleratorName::Never) {
                return None;
            }
            if !thin_since.is_some_and(|since| meta.last_modified >= since) {
                return None;
            }
            if (now - meta.last_modified).num_seconds() < min_age_secs {
                return None;
            }
            Some(ThinCandidate {
                relative: relative.to_owned(),
                location: meta.location.clone(),
                size: meta.size,
                sibling: pidx_stem.map(|stem| format!("{level}/{stem}.bin")),
                origin,
            })
        };
        if level > expected_max_level {
            debug!(
                path = %absolute,
                level,
                expected_max_level,
                "discovered SST level deeper than retained manifests/configuration"
            );
        }
        if live.contains(relative) {
            report.live_sst_bytes = report.live_sst_bytes.saturating_add(meta.size);
            if build_only.paths.contains(relative) {
                report.build_basis_retained += 1;
                report.build_basis_retained_bytes =
                    report.build_basis_retained_bytes.saturating_add(meta.size);
                tally(&mut report, KEEP, "build_basis");
            } else {
                tally(&mut report, KEEP, "live");
            }
            continue;
        }
        if window_set.contains(relative) {
            // Kept for the restore point window: a version in it references
            // the object. Reported as live (3.6 accounting).
            report.live_sst_bytes = report.live_sst_bytes.saturating_add(meta.size);
            tally(&mut report, KEEP, "live");
            // A window version that names it as a mandatory file keeps it
            // whatever its name says.
            if !window_set.mandatory.contains(relative) {
                thin_pending.extend(thin_candidate(ThinOrigin::WindowVersion));
            }
            continue;
        }
        match classify(
            meta.last_modified,
            superseded.paths.contains(relative),
            true,
        ) {
            Verdict::Retain => {
                report.restore_window_retained += 1;
                report.restore_window_bytes = report.restore_window_bytes.saturating_add(meta.size);
                tally(&mut report, KEEP, "restore_window");
                thin_pending.extend(thin_candidate(ThinOrigin::WindowTime));
                continue;
            }
            Verdict::TooYoung => {
                report.skipped_too_young += 1;
                debug!(path = %absolute, "orphan candidate too young, deferring");
                tally(&mut report, KEEP, "too_young");
                continue;
            }
            Verdict::InFlight => {
                report.skipped_in_flight += 1;
                tally(&mut report, KEEP, "in_flight");
                continue;
            }
            Verdict::Reclaim { superseded } => {
                if superseded {
                    report.superseded_reclaimed += 1;
                    report.superseded_bytes_freed =
                        report.superseded_bytes_freed.saturating_add(meta.size);
                    tally(&mut report, RECLAIM, "superseded");
                } else {
                    tally(&mut report, RECLAIM, "orphan");
                }
            }
        }
        if file_name.ends_with(".bin") {
            reclaimed_bins.insert(format!("{level}/{file_name}"));
        }
        report.orphans_found += 1;
        report.bytes_freed = report.bytes_freed.saturating_add(meta.size);
        if delete {
            queued.paths.push(meta.location.clone());
            if queued.full(&recheck)
                && run_sst_deletes(&mut queued, &store, &mut report, &mut recheck).await?
            {
                settle_pidx(&mut report, &sst_bins, pending_pidx);
                return Ok(report);
            }
        }
    }
    // What is still queued goes before anything later in the pass.
    if run_sst_deletes(&mut queued, &store, &mut report, &mut recheck).await? {
        settle_pidx(&mut report, &sst_bins, pending_pidx);
        return Ok(report);
    }
    settle_pidx(&mut report, &sst_bins, std::mem::take(&mut pending_pidx));

    // Thin restore points (`SweepOptions::thin`): settle the sibling rule
    // against this listing, then mark and delete.
    if let Some(thin) = thin {
        let candidates: std::collections::BTreeMap<String, ThinCandidate> = thin_pending
            .into_iter()
            .filter(|c| {
                c.sibling
                    .as_ref()
                    .is_none_or(|bin| sst_bins.contains(bin) && !reclaimed_bins.contains(bin))
            })
            .map(|c| (c.relative.clone(), c))
            .collect();
        let pass = ThinPass {
            store: &store,
            paths,
            thin,
            now,
            delete,
            horizon,
            window_version: window.map_or(0, |w| w.version),
            epoch: current.manifest.epoch.0,
            live: &live,
        };
        if pass
            .run(candidates, &honoured, now_unix, &mut report, &mut recheck)
            .await?
        {
            return Ok(report);
        }
    }

    // Reclaim dead WAL segments. Without this every `commit_batch` leaves one
    // immutable `wal/<seq>.wal` behind forever (flush only clears the manifest
    // references). Derived safety rule — a segment may be deleted iff BOTH hold:
    //
    // 1. No manifest version at or above the retention horizon lists its `seq`
    //    in `wal_segments`. Recovery (`recover_memtable_with_snapshot`) replays
    //    exactly the segments the manifest it is handed references — it never
    //    lists the `wal/` prefix — and `WriterSession::open` uses the `wal/`
    //    LIST only to seed the next seq above every visible segment. So an
    //    unreferenced segment is read by nobody: it is either an orphan from a
    //    commit that failed before the pointer CAS (its records were never
    //    acked) or a segment a flush already drained into SSTs that every
    //    retained version references (its records are durable elsewhere).
    // 2. The object is older than `min_age` — or, when a retired version
    //    referenced it, older than `superseded_min_age`. A commit PUTs the
    //    segment BEFORE the pointer CAS lands; in that window it is referenced
    //    by no version yet, but the very next manifest will reference it and
    //    the client is acked on the CAS — deleting it then would lose acked
    //    writes at the next crash. A segment a retired version references
    //    already had its CAS land, so only the short grace applies.
    //
    // Deleting a segment cannot cause a later seq collision either: writers
    // pick the next seq strictly above every segment still VISIBLE, and once
    // the object is gone `PutMode::Create` on its path succeeds again, while
    // a re-used seq can never interleave with retained history because every
    // retained seq is, by rule 1, still visible.
    let wal_dir = paths.wal_dir();
    let mut wal_objects = store.list(Some(&wal_dir));
    while let Some(meta) = wal_objects.try_next().await.map_err(Error::ObjectStore)? {
        report.store_wal_bytes = report.store_wal_bytes.saturating_add(meta.size);
        // Segments are `<16-hex-digits>.wal`; anything else under the prefix
        // is not ours to judge, so leave it alone.
        let Some(seq) = meta
            .location
            .filename()
            .and_then(|name| name.strip_suffix(".wal"))
            .and_then(|hex| u64::from_str_radix(hex, 16).ok())
        else {
            report.tally("wal_other", KEEP, "unrecognised", meta.size);
            continue;
        };
        if live.wal.contains(&seq) || window_set.wal.contains(&seq) {
            report.live_wal_bytes = report.live_wal_bytes.saturating_add(meta.size);
            report.tally("wal", KEEP, "live", meta.size);
            continue;
        }
        match classify(meta.last_modified, superseded.wal.contains(&seq), false) {
            Verdict::Retain => {
                report.restore_window_retained += 1;
                report.restore_window_bytes = report.restore_window_bytes.saturating_add(meta.size);
                report.tally("wal", KEEP, "restore_window", meta.size);
                continue;
            }
            Verdict::TooYoung | Verdict::InFlight => {
                report.skipped_too_young += 1;
                debug!(path = %meta.location, "dead WAL segment too young, deferring");
                report.tally("wal", KEEP, "too_young", meta.size);
                continue;
            }
            Verdict::Reclaim { superseded } => {
                if superseded {
                    report.superseded_reclaimed += 1;
                    report.superseded_bytes_freed =
                        report.superseded_bytes_freed.saturating_add(meta.size);
                    report.tally("wal", RECLAIM, "superseded", meta.size);
                } else {
                    report.tally("wal", RECLAIM, "orphan", meta.size);
                }
            }
        }
        report.wal_segments_reclaimed += 1;
        report.wal_bytes_freed = report.wal_bytes_freed.saturating_add(meta.size);
        if delete {
            queued.paths.push(meta.location.clone());
            if queued.full(&recheck) {
                let deleted = queued.run(&store, false).await?;
                if recheck.after_deletes(deleted.len(), &mut report).await? {
                    return Ok(report);
                }
            }
        }
    }
    // Every dead segment goes before the manifest bodies below.
    let deleted = queued.run(&store, false).await?;
    if recheck.after_deletes(deleted.len(), &mut report).await? {
        return Ok(report);
    }

    // Reclaim superseded manifest snapshots, after the objects they named.
    // Every commit / flush / compaction writes an immutable
    // `manifest/v{N}.json` and nothing else removes the old ones. A snapshot
    // at version N is reachable only through `load_manifest_at(N)`, which the
    // engine calls for versions at or above the horizon (a reader pinned at
    // `horizon` loads exactly `v{horizon}.json`, and `current.json` points at
    // `current_version >= horizon`). Versions strictly below the horizon are
    // reachable by no live reader, so they become reclaimable — the same
    // retention-horizon argument that makes the SST sweep safe. A retired body
    // the fast path loaded goes now (its successor committed at least
    // `superseded_min_age` ago); any other waits out `min_age`, the guard for
    // the body-PUT-then-pointer-CAS race.
    for meta in manifest_objects {
        // Classify by filename. Manifest bodies are `v{16-hex}.json` directly
        // under `manifest/`; pointer files (RFC-029) are `p{16-hex}.json` under
        // `manifest/pointer/`, which the recursive LIST also returned. The
        // legacy `current.json` and anything else fail both parses and are
        // left untouched.
        let Some((is_pointer, version)) = parse_manifest_object(&meta.location) else {
            report.tally("manifest_other", KEEP, "unrecognised", meta.size);
            continue;
        };
        let family = if is_pointer {
            "manifest_pointer"
        } else {
            "manifest_body"
        };
        // Keep current and every version a pinned reader could still load. For
        // pointers this also keeps the family contiguous over [horizon,
        // current], which load_current's forward HEAD probe relies on.
        // Bodies also stay for the restore point window and point leases;
        // history is read by `load_manifest_at`, which needs no pointer.
        if version >= horizon {
            report.tally(family, KEEP, "retained", meta.size);
            continue;
        }
        if is_pointer && advisory_floor.is_some_and(|floor| version >= floor) {
            report.tally(family, KEEP, "advisory", meta.size);
            continue;
        }
        if !is_pointer && version >= body_floor {
            report.tally(family, KEEP, "window_floor", meta.size);
            continue;
        }
        if !is_pointer && point_versions.contains(&version) {
            report.tally(family, KEEP, "point_pinned", meta.size);
            continue;
        }
        let fast = !is_pointer && fast_retired.contains(&version);
        let age_secs = (now - meta.last_modified).num_seconds();
        if !fast && age_secs < min_age_secs {
            report.skipped_too_young += 1;
            debug!(path = %meta.location, age_secs, "retired manifest/pointer object too young, deferring");
            report.tally(family, KEEP, "too_young", meta.size);
            continue;
        }
        report.tally(
            family,
            RECLAIM,
            if fast { "superseded" } else { "retired" },
            meta.size,
        );
        if is_pointer {
            report.pointer_files_reclaimed += 1;
            report.pointer_bytes_freed = report.pointer_bytes_freed.saturating_add(meta.size);
        } else {
            report.manifest_snapshots_reclaimed += 1;
            report.manifest_bytes_freed = report.manifest_bytes_freed.saturating_add(meta.size);
        }
        if delete {
            queued.paths.push(meta.location.clone());
            if queued.full(&recheck) {
                let deleted = queued.run(&store, true).await?;
                if recheck.after_deletes(deleted.len(), &mut report).await? {
                    return Ok(report);
                }
            }
        }
    }
    let deleted = queued.run(&store, true).await?;
    if recheck.after_deletes(deleted.len(), &mut report).await? {
        return Ok(report);
    }

    // Beside compaction steps, `build/` is left alone: a running build
    // writes its chunks and checkpoints from inside a step.
    if opts.in_flight.is_none()
        && sweep_build_jobs(
            store.as_ref(),
            paths,
            &current.manifest,
            &build_leases,
            now,
            min_age_secs,
            delete,
            &mut report,
            &mut recheck,
        )
        .await?
    {
        return Ok(report);
    }

    // Reclaim a stale `memtable_snapshot.bin`. The snapshot is a cold-start
    // cache over the CURRENT manifest's unflushed WAL closure; version 2 names
    // that exact descriptor vector. A flush can garbage-collect the highest
    // LSN and make an SST high-water decrease, so an LSN comparison is not a
    // safe staleness proof. Exact WAL binding is: once it differs from the
    // current manifest, recovery cannot consume it and the object is pure
    // storage cost. On any doubt — legacy/corrupt/future wire — leave it
    // alone. `min_age` guards the window where the writer overwrites the
    // object with a fresh snapshot right after our GET.
    let snap_path = paths.memtable_snapshot();
    match store.get(&snap_path).await {
        Ok(res) => {
            let meta = res.meta.clone();
            let body = res.bytes().await.map_err(Error::ObjectStore)?;
            let stale = crate::recovery::decode_memtable_snapshot(&body)
                .map(|snapshot| !snapshot.covers_manifest(&current.manifest))
                .unwrap_or(false);
            if !stale {
                report.tally("memtable_snapshot", KEEP, "current", meta.size);
            }
            if stale {
                let age_secs = (now - meta.last_modified).num_seconds();
                if age_secs < min_age_secs {
                    report.skipped_too_young += 1;
                    debug!(path = %snap_path, age_secs, "stale memtable snapshot too young, deferring");
                    report.tally("memtable_snapshot", KEEP, "too_young", meta.size);
                } else {
                    report.tally("memtable_snapshot", RECLAIM, "stale", meta.size);
                    report.memtable_snapshots_reclaimed += 1;
                    report.memtable_snapshot_bytes_freed = report
                        .memtable_snapshot_bytes_freed
                        .saturating_add(meta.size);
                    if delete {
                        store.delete(&snap_path).await.map_err(Error::ObjectStore)?;
                    }
                }
            }
        }
        Err(object_store::Error::NotFound { .. }) => {}
        Err(other) => return Err(Error::ObjectStore(other)),
    }

    Ok(report)
}

/// Where a thinning candidate's keep came from, for the report.
#[derive(Debug, Clone, Copy)]
enum ThinOrigin {
    /// A restore point window version references it (`window_set`).
    WindowVersion,
    /// Kept by the window's write-time rule (`restore_window`).
    WindowTime,
}

/// One accelerator the thinning pass may mark or delete.
#[derive(Debug, Clone)]
struct ThinCandidate {
    relative: String,
    location: object_store::path::Path,
    size: u64,
    /// `<level>/<stem>.bin`: the sibling a paged `.pidx` needs.
    sibling: Option<String>,
    origin: ThinOrigin,
}

/// Deletions one thinning batch runs before it counts them for the pin
/// re-check.
const THIN_DELETE_BATCH: usize = 256;
/// Deletions of a thinning batch in flight at once.
const THIN_DELETE_CONCURRENCY: usize = 16;

/// The thinning step of one sweep pass ([`SweepOptions::thin`]).
struct ThinPass<'a> {
    store: &'a std::sync::Arc<dyn object_store::ObjectStore>,
    paths: &'a crate::paths::NamespacePaths,
    thin: ThinOptions,
    now: chrono::DateTime<Utc>,
    delete: bool,
    horizon: u64,
    window_version: u64,
    epoch: u64,
    live: &'a ObjectSet,
}

impl ThinPass<'_> {
    /// Read the marks, mark the new candidates, then delete the candidates
    /// that a mark past its grace holds, re-checking the pin leases before
    /// the first deletion and every `recheck.every` deletions. `Ok(true)`
    /// means a lease stopped the pass.
    async fn run(
        &self,
        candidates: std::collections::BTreeMap<String, ThinCandidate>,
        honoured: &std::collections::HashMap<String, crate::pin::PinLease>,
        now_unix: i64,
        report: &mut JanitorReport,
        recheck: &mut PinRecheck<'_>,
    ) -> Result<bool> {
        use futures::StreamExt;
        let store = self.store;
        report.thin_candidates = candidates.len();
        report.thin_candidate_bytes = candidates.values().map(|c| c.size).sum();

        // 1. Every mark: what it holds is pending (marked once only), and
        //    what a mark past its grace holds may go now.
        let marks_dir = self.paths.gc_marks_dir();
        let mut marks: Vec<(object_store::ObjectMeta, ThinMark)> = Vec::new();
        let mut listing = store.list(Some(&marks_dir));
        while let Some(meta) = listing.try_next().await.map_err(Error::ObjectStore)? {
            let body = match store.get(&meta.location).await {
                Ok(res) => res.bytes().await.map_err(Error::ObjectStore)?,
                Err(object_store::Error::NotFound { .. }) => continue,
                Err(other) => return Err(Error::ObjectStore(other)),
            };
            match serde_json::from_slice::<ThinMark>(&body) {
                Ok(mark) if mark.rule == THIN_MARK_RULE => marks.push((meta, mark)),
                _ => {
                    // Kept and ignored: nothing it names is deleted for it.
                    report.thin_marks_corrupt += 1;
                    warn!(path = %meta.location, "undecodable thinning mark; leaving it alone");
                }
            }
        }
        marks.sort_by(|a, b| {
            (a.0.last_modified, a.0.location.as_ref())
                .cmp(&(b.0.last_modified, b.0.location.as_ref()))
        });
        report.thin_marks_pending = marks.len();
        let pending: HashSet<&str> = marks
            .iter()
            .flat_map(|(_, mark)| mark.paths.iter().map(String::as_str))
            .collect();

        // 2. Mark the candidates no pending mark holds, at most
        //    `max_deletes` paths per mark object.
        let fresh: Vec<&String> = candidates
            .keys()
            .filter(|path| !pending.contains(path.as_str()))
            .collect();
        report.thin_marked = fresh.len();
        if self.delete {
            let stamp = u64::try_from(self.now.timestamp_millis()).unwrap_or(0);
            for (seq, chunk) in fresh.chunks(self.thin.max_deletes.max(1)).enumerate() {
                let mark = ThinMark {
                    rule: THIN_MARK_RULE.to_owned(),
                    window_version: self.window_version,
                    horizon: self.horizon,
                    created_unix: self.now.timestamp(),
                    paths: chunk.iter().map(|path| (*path).clone()).collect(),
                };
                let body = serde_json::to_vec(&mark)
                    .map_err(|e| Error::invariant(format!("thinning mark: {e}")))?;
                let name = format!("{:016x}-{stamp:016x}-{seq:04x}.json", self.epoch);
                match store
                    .put_opts(
                        &self.paths.gc_mark(&name),
                        object_store::PutPayload::from(body),
                        object_store::PutOptions {
                            mode: object_store::PutMode::Create,
                            ..Default::default()
                        },
                    )
                    .await
                {
                    Ok(_) => {}
                    Err(object_store::Error::AlreadyExists { .. }) => {
                        // Another pass wrote this name: its paths are marked
                        // next pass.
                        report.thin_marked = report.thin_marked.saturating_sub(chunk.len());
                        warn!(
                            mark = name,
                            "thinning mark name already taken; marking next pass"
                        );
                    }
                    Err(other) => return Err(Error::ObjectStore(other)),
                }
            }
        }

        // 3. Delete what the marks past their grace hold, re-checked against
        //    this pass: still a candidate (outside the live set, the sibling
        //    `.bin` listed and kept, inside the window, past `min_age`).
        let grace = chrono::Duration::from_std(self.thin.grace).unwrap_or(chrono::Duration::MAX);
        let mut budget = self.thin.max_deletes;
        let mut done: HashSet<&str> = HashSet::new();
        let mut pins_checked = false;
        for (meta, mark) in &marks {
            if budget == 0 {
                break;
            }
            if self.now.signed_duration_since(meta.last_modified) < grace {
                continue;
            }
            let mut targets: Vec<&ThinCandidate> = Vec::new();
            let mut complete = true;
            for path in &mark.paths {
                if done.contains(path.as_str()) {
                    continue;
                }
                match candidates.get(path) {
                    Some(candidate) => {
                        if targets.len() == budget {
                            complete = false;
                            break;
                        }
                        done.insert(path.as_str());
                        targets.push(candidate);
                    }
                    None if self.live.contains(path) => report.thin_skipped_live += 1,
                    // Gone already, or no longer eligible (the window moved
                    // past it, its sibling went): not ours to delete now.
                    None => {}
                }
            }
            report.thin_due += targets.len();
            budget -= targets.len();
            if !self.delete {
                for candidate in &targets {
                    retally_thinned(report, candidate);
                }
                if !complete {
                    break;
                }
                continue;
            }
            if !targets.is_empty() && !pins_checked {
                pins_checked = true;
                if pins_changed_below_horizon(
                    store.as_ref(),
                    self.paths,
                    now_unix,
                    honoured,
                    self.horizon,
                )
                .await?
                {
                    warn!(
                        horizon = self.horizon,
                        "retention pin arrived before thinning; skipping deletions this pass"
                    );
                    report.aborted_by_pin = true;
                    return Ok(true);
                }
            }
            let mut rest: &[&ThinCandidate] = &targets;
            while !rest.is_empty() {
                let n = rest
                    .len()
                    .min(THIN_DELETE_BATCH)
                    .min(recheck.deletes_until_check());
                let (batch, tail) = rest.split_at(n);
                let owned: Vec<(usize, object_store::path::Path)> = batch
                    .iter()
                    .enumerate()
                    .map(|(i, candidate)| (i, candidate.location.clone()))
                    .collect();
                let deleting = std::sync::Arc::clone(store);
                let results: Vec<(usize, object_store::Result<()>)> = futures::stream::iter(owned)
                    .map(move |(i, location)| {
                        let store = std::sync::Arc::clone(&deleting);
                        async move { (i, store.delete(&location).await) }
                    })
                    .buffer_unordered(THIN_DELETE_CONCURRENCY)
                    .collect()
                    .await;
                let mut failed = None;
                let mut deleted = 0usize;
                for (i, result) in results {
                    let candidate = batch[i];
                    match result {
                        // NotFound: deleted by an earlier, interrupted pass.
                        Ok(()) | Err(object_store::Error::NotFound { .. }) => {
                            crate::range_cache::forget_create_only_head(store, &candidate.location);
                            report.thin_deleted += 1;
                            report.thin_bytes_deleted =
                                report.thin_bytes_deleted.saturating_add(candidate.size);
                            retally_thinned(report, candidate);
                            deleted += 1;
                        }
                        Err(other) => {
                            failed.get_or_insert(other);
                        }
                    }
                }
                if let Some(error) = failed {
                    // The mark stays: the next pass resumes where this one
                    // stopped.
                    return Err(Error::ObjectStore(error));
                }
                if recheck.after_deletes(deleted, report).await? {
                    return Ok(true);
                }
                rest = tail;
            }
            if !complete {
                break;
            }
            match store.delete(&meta.location).await {
                Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
                Err(other) => return Err(Error::ObjectStore(other)),
            }
        }
        if report.thin_deleted > 0 || report.thin_marked > 0 {
            debug!(
                marked = report.thin_marked,
                deleted = report.thin_deleted,
                bytes = report.thin_bytes_deleted,
                skipped_live = report.thin_skipped_live,
                "thinned restore point accelerators"
            );
        }
        Ok(false)
    }
}

/// Move one thinned object's row in [`JanitorReport::classes`] from the keep
/// it was counted under to `sst_accelerator`/`reclaim`/`thinned`, and take it
/// out of the window accounting.
fn retally_thinned(report: &mut JanitorReport, candidate: &ThinCandidate) {
    let size = candidate.size;
    match candidate.origin {
        ThinOrigin::WindowVersion => {
            report.untally("sst_accelerator", KEEP, "live", size);
            report.live_sst_bytes = report.live_sst_bytes.saturating_sub(size);
        }
        ThinOrigin::WindowTime => {
            report.untally("sst_accelerator", KEEP, "restore_window", size);
            report.restore_window_retained = report.restore_window_retained.saturating_sub(1);
            report.restore_window_bytes = report.restore_window_bytes.saturating_sub(size);
        }
    }
    report.tally("sst_accelerator", RECLAIM, "thinned", size);
}

/// Step 7 of the sweep: `build/` (see the module docs). `leases` are the
/// unexpired build leases the sweep honoured, by job, with their write times.
#[allow(clippy::too_many_arguments)]
async fn sweep_build_jobs(
    store: &dyn object_store::ObjectStore,
    paths: &crate::paths::NamespacePaths,
    current: &crate::manifest::Manifest,
    leases: &std::collections::HashMap<String, chrono::DateTime<Utc>>,
    now: chrono::DateTime<Utc>,
    min_age_secs: i64,
    delete: bool,
    report: &mut JanitorReport,
    recheck: &mut PinRecheck<'_>,
) -> Result<bool> {
    let build_dir = paths.build_dir();
    let mut jobs: std::collections::BTreeMap<String, Vec<object_store::ObjectMeta>> =
        Default::default();
    let mut listing = store.list(Some(&build_dir));
    while let Some(meta) = listing.try_next().await.map_err(Error::ObjectStore)? {
        report.build_objects += 1;
        report.build_bytes = report.build_bytes.saturating_add(meta.size);
        let Some(job) = meta
            .location
            .prefix_match(&build_dir)
            .and_then(|mut parts| parts.next())
            .map(|part| part.as_ref().to_owned())
        else {
            report.tally("build", KEEP, "unrecognised", meta.size);
            continue;
        };
        jobs.entry(job).or_default().push(meta);
    }
    let old_enough =
        |modified: chrono::DateTime<Utc>| (now - modified).num_seconds() >= min_age_secs;
    for (job, objects) in &jobs {
        let checkpoint = crate::search_build::latest_checkpoint_in(store, objects, job).await?;
        let lease_live = leases.contains_key(job);
        let live = lease_live
            && checkpoint
                .as_ref()
                .is_some_and(|checkpoint| checkpoint.applies_to(current));
        let keep: HashSet<String> = match (&checkpoint, live) {
            (Some(checkpoint), true) => checkpoint
                .chunk_names()
                .map(str::to_owned)
                .chain(std::iter::once(
                    paths
                        .build_checkpoint(job, checkpoint.seq)
                        .filename()
                        .unwrap_or_default()
                        .to_owned(),
                ))
                .collect(),
            _ => HashSet::new(),
        };
        if live {
            report.build_jobs_live += 1;
        }
        for meta in objects {
            let name = meta.location.filename().unwrap_or_default();
            if keep.contains(name) {
                report.tally("build", KEEP, "live_job", meta.size);
                continue;
            }
            if !old_enough(meta.last_modified) {
                report.skipped_too_young += 1;
                report.tally("build", KEEP, "too_young", meta.size);
                continue;
            }
            report.build_objects_reclaimed += 1;
            report.build_bytes_freed = report.build_bytes_freed.saturating_add(meta.size);
            report.tally("build", RECLAIM, "dead_job", meta.size);
            if delete {
                match store.delete(&meta.location).await {
                    Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
                    Err(other) => return Err(Error::ObjectStore(other)),
                }
                if recheck.after_delete(report).await? {
                    return Ok(true);
                }
            }
        }
        // A dead job's lease would hold its basis until it expires: release
        // it once the job has a checkpoint that no longer applies, or has
        // none and nothing younger than `min_age`.
        let dead = match &checkpoint {
            Some(_) => !live,
            None => objects.iter().all(|meta| old_enough(meta.last_modified)),
        };
        if dead && lease_live && leases.get(job).is_some_and(|written| old_enough(*written)) {
            report.build_objects_reclaimed += 1;
            report.tally("build", RECLAIM, "dead_job", 0);
            if delete {
                match store.delete(&paths.build_pin_object(job)).await {
                    Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
                    Err(other) => return Err(Error::ObjectStore(other)),
                }
            }
        }
    }
    // A build lease without any job object left (its holder deleted the job
    // but not the lease, or never uploaded anything).
    for (job, written) in leases {
        if !jobs.contains_key(job) && old_enough(*written) {
            report.build_objects_reclaimed += 1;
            report.tally("build", RECLAIM, "dead_job", 0);
            if delete {
                match store.delete(&paths.build_pin_object(job)).await {
                    Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
                    Err(other) => return Err(Error::ObjectStore(other)),
                }
            }
        }
    }
    Ok(false)
}

/// Count the `.eqidx_*` / `.idx_*` `.pidx` objects the SST loop held back,
/// now that every `.bin` of the listing is known: `sst_accelerator` when the
/// sibling `.bin` is present (the `paged` copy), `sst` otherwise (a primary
/// index body).
fn settle_pidx(
    report: &mut JanitorReport,
    bins: &HashSet<String>,
    pending: Vec<(String, &'static str, &'static str, u64)>,
) {
    for (sibling, action, reason, bytes) in pending {
        let family = if bins.contains(&sibling) {
            "sst_accelerator"
        } else {
            "sst"
        };
        report.tally(family, action, reason, bytes);
    }
}

#[cfg(test)]
#[path = "janitor_thin_tests.rs"]
mod thin_tests;

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use bytes::Bytes;
    use namidb_core::{LabelDef, NamespaceId, NodeId, PropertyDef, Schema, SchemaBuilder};
    use object_store::memory::InMemory;
    use object_store::{ObjectStore, PutPayload};
    use uuid::Uuid;

    use super::*;
    use crate::compact::compact_l0_to_l1;
    use crate::fence::WriterFence;
    use crate::flush::{flush, NodeWriteRecord};
    use crate::ingest::{CommitOutcome, WriterSession};
    use crate::manifest::ManifestStore;
    use crate::memtable::{MemKey, MemOp, Memtable};
    use crate::paths::NamespacePaths;
    use crate::pin::{PinLease, PinScope, RetentionPin};
    use namidb_core::{DataType, Value};

    fn make_store() -> Arc<dyn ObjectStore> {
        Arc::new(InMemory::new())
    }

    fn make_paths(name: &str) -> NamespacePaths {
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
    }

    fn person_label() -> LabelDef {
        LabelDef {
            name: "Person".into(),
            properties: vec![PropertyDef::new("name", DataType::Utf8, false)
                .unwrap()
                .with_indexed(true)],
        }
    }

    fn node_record(name: &str) -> NodeWriteRecord {
        let mut props = std::collections::BTreeMap::new();
        props.insert("name".into(), Value::Str(name.into()));
        NodeWriteRecord {
            properties: props,
            schema_version: 1,
            ..Default::default()
        }
    }

    fn node_payload(name: &str) -> Bytes {
        node_record(name).encode().unwrap()
    }

    fn person_schema() -> Schema {
        SchemaBuilder::new().label(person_label()).unwrap().build()
    }

    /// Commit `names` through a fresh `WriterSession`, one commit (= one WAL
    /// segment) per name, and return the session plus the per-commit
    /// `(manifest_version, wal_seq)` pairs.
    async fn session_with_commits(
        store: &Arc<dyn ObjectStore>,
        paths: &NamespacePaths,
        names: &[&str],
    ) -> (WriterSession, Vec<(u64, u64)>) {
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let mut commits = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            session
                .upsert_node("Person", sorted_node_id(i as u8 + 1), &node_record(name))
                .unwrap();
            match session.commit_batch().await.unwrap() {
                CommitOutcome::Committed {
                    manifest_version,
                    wal_seq,
                    ..
                } => commits.push((manifest_version, wal_seq)),
                other => panic!("expected Committed, got {other:?}"),
            }
        }
        (session, commits)
    }

    fn sorted_node_id(b: u8) -> NodeId {
        let mut bytes = [0u8; 16];
        bytes[15] = b;
        NodeId::from_uuid(Uuid::from_bytes(bytes))
    }

    async fn flush_one_node(
        ms: &ManifestStore,
        fence: &WriterFence,
        base: &crate::manifest::LoadedManifest,
        schema: &Schema,
        id: NodeId,
        name: &str,
        lsn: u64,
    ) -> crate::manifest::LoadedManifest {
        let mut mt = Memtable::new();
        mt.apply(MemKey::Node { id }, lsn, MemOp::Upsert(node_payload(name)));
        let frozen = mt.freeze();
        flush(ms, fence, base, &frozen, schema.clone())
            .await
            .unwrap()
            .committed
    }

    /// Plan item 31: the janitor against ACTIVE search state. The barrier,
    /// base and delta objects of an Active generation are live — a sweep at
    /// any horizon must not touch them. Once a consolidation retires the old
    /// generation, a sweep whose horizon still pins the old manifest must
    /// preserve the retired bodies (a pinned reader may still be serving
    /// them), and only a sweep past that horizon reclaims them.
    #[cfg(feature = "text-index")]
    // The std-mutex env guard is deliberately held across awaits: it
    // serializes the whole test body against process-global policy env.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn sweep_preserves_active_search_generations_until_the_horizon_passes() {
        use crate::manifest::TextIndexDescriptor;
        use crate::read::Snapshot;

        let _env_lock = crate::test_support::SEARCH_COMPACTION_ENV
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env_restore = crate::test_support::SearchCompactionEnvRestore::configure();

        let store = make_store();
        let paths = make_paths("janitor-active-search");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        writer
            .register_text_index(
                TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
                false,
            )
            .await
            .unwrap();
        let schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![PropertyDef::new("body", DataType::Utf8, true).unwrap()],
            })
            .unwrap()
            .build();
        for body in ["alpha one", "alpha two", "beta three"] {
            let mut props = std::collections::BTreeMap::new();
            props.insert("body".to_string(), Value::Str(body.to_string()));
            writer
                .upsert_node(
                    "Doc",
                    NodeId::new(),
                    &NodeWriteRecord {
                        properties: props,
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        writer.flush(schema.clone()).await.unwrap();
        writer.compact_l0(&schema).await.unwrap();

        let ms = ManifestStore::new(store.clone(), paths.clone());
        let settled = ms.load_current().await.unwrap();
        let state = settled
            .manifest
            .search_lsm
            .iter()
            .find(|state| state.index_name == "doc_ft")
            .expect("active text generation");
        let mut generation_paths: Vec<String> = state
            .segments
            .iter()
            .filter_map(|segment| {
                settled
                    .manifest
                    .ssts
                    .iter()
                    .find(|descriptor| descriptor.id == segment.sst_id)
                    .map(|descriptor| descriptor.path.clone())
            })
            .collect();
        if let Some(barrier_id) = state.compat_barrier_sst_id {
            generation_paths.extend(
                settled
                    .manifest
                    .ssts
                    .iter()
                    .filter(|descriptor| descriptor.id == barrier_id)
                    .map(|descriptor| descriptor.path.clone()),
            );
        }
        assert!(
            generation_paths.len() >= 2,
            "generation must have at least a body and a barrier"
        );
        let old_version = settled.manifest.version;

        // 1. Active generation, max horizon: the consolidation's leftovers
        // (pre-consolidation deltas) are legitimate garbage, but nothing of
        // the ACTIVE generation may be touched.
        let _ = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 10, true)
            .await
            .unwrap();
        for path in &generation_paths {
            let absolute = format!("{}/{}", paths.namespace_prefix().as_ref(), path);
            store
                .head(&object_store::path::Path::from(absolute))
                .await
                .expect("active generation object must survive the sweep");
        }

        // 2. Retire the generation: more docs, flush, force-base consolidate.
        for body in ["alpha four", "beta five"] {
            let mut props = std::collections::BTreeMap::new();
            props.insert("body".to_string(), Value::Str(body.to_string()));
            writer
                .upsert_node(
                    "Doc",
                    NodeId::new(),
                    &NodeWriteRecord {
                        properties: props,
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        writer.flush(schema.clone()).await.unwrap();
        writer.compact_l0(&schema).await.unwrap();
        let current = ms.load_current().await.unwrap();
        let retired: Vec<String> = generation_paths
            .iter()
            .filter(|path| {
                !current
                    .manifest
                    .ssts
                    .iter()
                    .any(|descriptor| &descriptor.path == *path)
            })
            .cloned()
            .collect();
        assert!(
            !retired.is_empty(),
            "the consolidation must have retired at least one old object"
        );

        // 3. A sweep whose horizon still pins the OLD version keeps the
        // retired bodies, and a reader pinned there still serves.
        sweep_orphans(&ms, old_version, Duration::from_secs(0), 10, true)
            .await
            .unwrap();
        for path in &retired {
            let absolute = format!("{}/{}", paths.namespace_prefix().as_ref(), path);
            store
                .head(&object_store::path::Path::from(absolute))
                .await
                .expect("a pinned horizon must preserve retired search objects");
        }
        let pinned_manifest = ms.load_manifest_at(old_version).await.unwrap();
        let pinned_loaded = crate::manifest::LoadedManifest::new(
            current.pointer.clone(),
            None,
            None,
            pinned_manifest,
        );
        let memtable = Memtable::new();
        let view = memtable.snapshot_view();
        let pinned = Snapshot::new(pinned_loaded, &view, store.clone(), paths.clone());
        let hits = pinned
            .text_search("doc_ft", "Doc", &crate::text::parse_query("alpha"), None)
            .await
            .unwrap()
            .expect("the pinned reader must still serve the retired generation");
        assert_eq!(hits.len(), 2, "the old snapshot sees the old corpus");

        // 4. Advancing the horizon reclaims the retired objects; the new
        // generation keeps serving.
        let report = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 10, true)
            .await
            .unwrap();
        assert!(
            report.orphans_deleted > 0,
            "past the horizon the retired generation is garbage"
        );
        for path in &retired {
            let absolute = format!("{}/{}", paths.namespace_prefix().as_ref(), path);
            assert!(
                store
                    .head(&object_store::path::Path::from(absolute))
                    .await
                    .is_err(),
                "retired object {path} must be reclaimed"
            );
        }
        let fresh = ms.load_current().await.unwrap();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(fresh, &view, store.clone(), paths.clone());
        let hits = snapshot
            .text_search("doc_ft", "Doc", &crate::text::parse_query("alpha"), None)
            .await
            .unwrap()
            .expect("the new generation must serve after the sweep");
        assert_eq!(hits.len(), 3);
    }

    #[tokio::test]
    async fn sweep_finds_no_orphans_when_manifest_references_everything() {
        let store = make_store();
        let paths = make_paths("janitor-clean");
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);
        let schema = SchemaBuilder::new().label(person_label()).unwrap().build();

        let _after = flush_one_node(&ms, &fence, &base, &schema, sorted_node_id(1), "A", 1).await;

        let current = ms.load_current().await.unwrap();
        let nodes = current
            .manifest
            .ssts
            .iter()
            .find(|sst| sst.kind == crate::manifest::SstKind::Nodes)
            .unwrap();
        assert!(
            nodes
                .node_locator
                .as_ref()
                .and_then(|locator| locator.property_pages.as_ref())
                .is_some(),
            "fixture must publish locator-bound node property pages"
        );
        assert!(
            nodes.equality_property_indices.iter().any(|index| {
                index.format == crate::manifest::PropertyIndexFormat::PagedV1
                    || index.paged.is_some()
            }),
            "fixture must cover both new live sidecar classes"
        );

        let report = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(report.orphans_found, 0);
        assert_eq!(report.orphans_deleted, 0);
        assert_eq!(report.bytes_freed, 0);
        assert_eq!(report.skipped_too_young, 0);
    }

    #[tokio::test]
    async fn sweep_identifies_and_deletes_a_planted_orphan() {
        let store = make_store();
        let paths = make_paths("janitor-orphan");
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);
        let schema = SchemaBuilder::new().label(person_label()).unwrap().build();

        // Real, manifest-referenced SST so the live set is non-empty.
        let _after = flush_one_node(&ms, &fence, &base, &schema, sorted_node_id(1), "A", 1).await;

        // Plant an extra body under sst/level0/ that no manifest references.
        let orphan = paths.sst_object(0, "0000-orphan-Person.parquet");
        let body: Bytes = b"orphan-body-bytes".to_vec().into();
        let orphan_size = body.len() as u64;
        store.put(&orphan, PutPayload::from(body)).await.unwrap();

        // Dry run: report should flag the orphan but the body must remain.
        let dry = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, false)
            .await
            .unwrap();
        assert_eq!(dry.orphans_found, 1);
        assert_eq!(dry.orphans_deleted, 0);
        assert_eq!(dry.bytes_freed, orphan_size);
        assert!(store.head(&orphan).await.is_ok(), "dry run must not delete");

        // Real run: deletes the orphan.
        let real = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(real.orphans_found, 1);
        assert_eq!(real.orphans_deleted, 1);
        assert_eq!(real.bytes_freed, orphan_size);
        assert!(
            store.head(&orphan).await.is_err(),
            "orphan must be gone after real sweep"
        );

        // Idempotent: a second sweep finds nothing.
        let again = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(again.orphans_found, 0);
    }

    #[tokio::test]
    async fn sweep_respects_min_age_safety_window() {
        let store = make_store();
        let paths = make_paths("janitor-young");
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let _base = ms.bootstrap(Uuid::now_v7()).await.unwrap();

        // Plant a fresh orphan.
        let orphan = paths.sst_object(0, "young-orphan.parquet");
        store
            .put(&orphan, PutPayload::from(Bytes::from_static(b"recent")))
            .await
            .unwrap();

        // min_age = 24h → the freshly-written orphan must be skipped.
        let report = sweep_orphans(&ms, u64::MAX, Duration::from_secs(86_400), 4, true)
            .await
            .unwrap();
        assert_eq!(report.orphans_found, 0);
        assert_eq!(report.orphans_deleted, 0);
        assert_eq!(report.skipped_too_young, 1);
        assert!(
            store.head(&orphan).await.is_ok(),
            "young orphan must survive the sweep"
        );
    }

    #[tokio::test]
    async fn sweep_discovers_deep_orphan_after_failed_compaction_cas() {
        let store = make_store();
        let paths = make_paths("janitor-levels");
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let _base = ms.bootstrap(Uuid::now_v7()).await.unwrap();

        // Model a flush orphan at L0 plus a prepared compaction that wrote its
        // L7 output before losing the manifest CAS. No retained manifest names
        // L7, so manifest high-water discovery alone cannot find it.
        let l0 = paths.sst_object(0, "l0-orphan.parquet");
        let l7 = paths.sst_object(7, "l7-failed-cas-orphan.parquet");
        store
            .put(&l0, PutPayload::from(Bytes::from_static(b"l0")))
            .await
            .unwrap();
        store
            .put(&l7, PutPayload::from(Bytes::from_static(b"l7")))
            .await
            .unwrap();

        // The legacy hint is deliberately shallower than the orphan.
        let report = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 1, true)
            .await
            .unwrap();
        assert_eq!(report.orphans_found, 2);
        assert_eq!(report.orphans_deleted, 2);
        assert!(store.head(&l0).await.is_err(), "l0 orphan must be deleted");
        assert!(
            store.head(&l7).await.is_err(),
            "the orphan beyond both configured and manifest levels must be deleted"
        );
    }

    /// With no live reader pinned (horizon clamps to current), every manifest
    /// snapshot below the current version is reclaimed; the current snapshot
    /// and the pointer survive and the namespace still loads.
    #[tokio::test]
    async fn sweep_reclaims_manifest_snapshots_below_horizon() {
        let store = make_store();
        let paths = make_paths("janitor-manifest-reclaim");
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);
        let schema = SchemaBuilder::new().label(person_label()).unwrap().build();

        // Four manifest versions: bootstrap v0, then three flushes (v1..v3).
        let v0 = base.manifest.version;
        let m1 = flush_one_node(&ms, &fence, &base, &schema, sorted_node_id(1), "A", 1).await;
        let m2 = flush_one_node(&ms, &fence, &m1, &schema, sorted_node_id(2), "B", 2).await;
        let m3 = flush_one_node(&ms, &fence, &m2, &schema, sorted_node_id(3), "C", 3).await;
        let (v1, v2, current) = (
            m1.manifest.version,
            m2.manifest.version,
            m3.manifest.version,
        );
        assert!(v0 < v1 && v1 < v2 && v2 < current);

        // Every old snapshot body exists before the sweep.
        for v in [v0, v1, v2] {
            assert!(store.head(&paths.manifest_version(v)).await.is_ok());
        }

        // horizon = u64::MAX clamps to the current version: only it is needed.
        let report = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(report.manifest_snapshots_reclaimed, 3);
        assert!(report.manifest_bytes_freed > 0);
        // RFC-029: the retired pointer files p0..p2 are reclaimed alongside the
        // manifest snapshots, counted on their own report fields.
        assert_eq!(report.pointer_files_reclaimed, 3);
        assert!(report.pointer_bytes_freed > 0);
        // The accumulating flushes leave every SST referenced by current, so no
        // SST orphans — only the retired manifest snapshots are reclaimed.
        assert_eq!(report.orphans_found, 0);

        for v in [v0, v1, v2] {
            assert!(
                store.head(&paths.manifest_version(v)).await.is_err(),
                "retired snapshot v{v} must be reclaimed"
            );
            assert!(
                store.head(&paths.pointer_version(v)).await.is_err(),
                "retired pointer p{v} must be reclaimed"
            );
        }
        assert!(
            store.head(&paths.manifest_version(current)).await.is_ok(),
            "the current snapshot must survive"
        );
        assert!(store.head(&paths.pointer_version(current)).await.is_ok());
        assert_eq!(ms.load_current().await.unwrap().manifest.version, current);

        // Idempotent: a second sweep reclaims nothing.
        let again = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(again.manifest_snapshots_reclaimed, 0);
    }

    /// A reader pinned at the retention horizon keeps its snapshot and every
    /// later one; only strictly-older snapshots are reclaimed.
    #[tokio::test]
    async fn sweep_keeps_manifest_snapshots_at_or_above_horizon() {
        let store = make_store();
        let paths = make_paths("janitor-manifest-horizon");
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);
        let schema = SchemaBuilder::new().label(person_label()).unwrap().build();

        let v0 = base.manifest.version;
        let m1 = flush_one_node(&ms, &fence, &base, &schema, sorted_node_id(1), "A", 1).await;
        let m2 = flush_one_node(&ms, &fence, &m1, &schema, sorted_node_id(2), "B", 2).await;
        let m3 = flush_one_node(&ms, &fence, &m2, &schema, sorted_node_id(3), "C", 3).await;
        let (v1, v2, current) = (
            m1.manifest.version,
            m2.manifest.version,
            m3.manifest.version,
        );

        // A reader is pinned at v2: the sweep must keep v2 and everything newer,
        // reclaiming only v0 and v1.
        let report = sweep_orphans(&ms, v2, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(report.manifest_snapshots_reclaimed, 2);

        assert!(store.head(&paths.manifest_version(v0)).await.is_err());
        assert!(store.head(&paths.manifest_version(v1)).await.is_err());
        assert!(
            store.head(&paths.manifest_version(v2)).await.is_ok(),
            "the pinned reader's snapshot must survive"
        );
        assert!(
            store.head(&paths.manifest_version(current)).await.is_ok(),
            "the current snapshot must survive"
        );
        assert!(store.head(&paths.pointer_version(current)).await.is_ok());
    }

    /// Acked-but-unflushed durability: a WAL segment the current manifest
    /// still references must survive the sweep, and a cold reopen must
    /// replay the committed rows out of it.
    #[tokio::test]
    async fn wal_sweep_preserves_acked_unflushed_writes() {
        let store = make_store();
        let paths = make_paths("janitor-wal-unflushed");
        let (session, commits) = session_with_commits(&store, &paths, &["Ada"]).await;
        let (_, seq) = commits[0];
        drop(session);

        let ms = ManifestStore::new(store.clone(), paths.clone());
        let report = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(
            report.wal_segments_reclaimed, 0,
            "a manifest-referenced segment is not reclaimable"
        );
        assert!(
            store.head(&paths.wal_segment(seq)).await.is_ok(),
            "the referenced segment body must survive the sweep"
        );

        // Cold reopen: recovery replays the segment; the acked row is there.
        let session2 = WriterSession::open(store, paths).await.unwrap();
        let snap = session2.snapshot();
        let view = snap
            .lookup_node("Person", sorted_node_id(1))
            .await
            .unwrap()
            .expect("acked-but-unflushed row must survive the sweep");
        assert_eq!(view.properties.get("name"), Some(&Value::Str("Ada".into())));
    }

    /// Once a flush drains the WAL into SSTs (and the horizon passes the
    /// flush), the segments are dead: the sweep reclaims them after
    /// `min_age`, and the rows still read back from the SSTs on reopen.
    #[tokio::test]
    async fn wal_sweep_reclaims_flushed_segments_after_min_age() {
        let store = make_store();
        let paths = make_paths("janitor-wal-flushed");
        let (mut session, commits) = session_with_commits(&store, &paths, &["Ada", "Bob"]).await;
        session.flush(person_schema()).await.unwrap();

        let ms = ManifestStore::new(store.clone(), paths.clone());

        // min_age = 24h: the segments are unreferenced but too young.
        let young = sweep_orphans(&ms, u64::MAX, Duration::from_secs(86_400), 4, true)
            .await
            .unwrap();
        assert_eq!(young.wal_segments_reclaimed, 0);
        for (_, seq) in &commits {
            assert!(
                store.head(&paths.wal_segment(*seq)).await.is_ok(),
                "young dead segment {seq} must be deferred"
            );
        }

        // Dry run past min_age: counted, not deleted.
        let dry = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, false)
            .await
            .unwrap();
        assert_eq!(dry.wal_segments_reclaimed, 2);
        assert!(dry.wal_bytes_freed > 0);
        assert!(store.head(&paths.wal_segment(commits[0].1)).await.is_ok());

        // Real run: both segments are reclaimed.
        let real = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(real.wal_segments_reclaimed, 2);
        for (_, seq) in &commits {
            assert!(
                store.head(&paths.wal_segment(*seq)).await.is_err(),
                "dead segment {seq} must be reclaimed"
            );
        }

        // Idempotent, and the flushed rows still read back after a cold
        // reopen (they live in SSTs now).
        let again = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(again.wal_segments_reclaimed, 0);
        drop(session);
        let session2 = WriterSession::open(store, paths).await.unwrap();
        let snap = session2.snapshot();
        for (i, name) in ["Ada", "Bob"].iter().enumerate() {
            let view = snap
                .lookup_node("Person", sorted_node_id(i as u8 + 1))
                .await
                .unwrap()
                .expect("flushed row must survive the WAL sweep");
            assert_eq!(
                view.properties.get("name"),
                Some(&Value::Str((*name).into()))
            );
        }
    }

    /// A segment referenced by a retained older manifest version (retention
    /// horizon below current) is kept even though the current version no
    /// longer references it.
    #[tokio::test]
    async fn wal_sweep_keeps_segments_referenced_by_retained_versions() {
        let store = make_store();
        let paths = make_paths("janitor-wal-horizon");
        let (mut session, commits) = session_with_commits(&store, &paths, &["Ada"]).await;
        let (v_commit, seq) = commits[0];
        // The flush clears the WAL refs from the NEW version; v_commit still
        // references the segment.
        session.flush(person_schema()).await.unwrap();

        let ms = ManifestStore::new(store.clone(), paths.clone());
        let pinned = sweep_orphans(&ms, v_commit, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(
            pinned.wal_segments_reclaimed, 0,
            "a segment referenced by a retained version must be kept"
        );
        assert!(store.head(&paths.wal_segment(seq)).await.is_ok());

        // Horizon advances past the flush: the segment becomes dead.
        let free = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(free.wal_segments_reclaimed, 1);
        assert!(store.head(&paths.wal_segment(seq)).await.is_err());
    }

    /// A `memtable_snapshot.bin` is kept while its exact WAL binding matches
    /// current unflushed state and reclaimed once a flush supersedes that
    /// closure.
    #[tokio::test]
    async fn sweep_reclaims_stale_memtable_snapshot_once_superseded() {
        let store = make_store();
        let paths = make_paths("janitor-snap-stale");
        let (mut session, _) = session_with_commits(&store, &paths, &["Ada"]).await;
        session.write_memtable_snapshot_now().await.unwrap();
        let snap_path = paths.memtable_snapshot();
        assert!(store.head(&snap_path).await.is_ok());

        let ms = ManifestStore::new(store.clone(), paths.clone());

        // Fresh snapshot (covers unflushed rows): must be kept.
        let fresh = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(fresh.memtable_snapshots_reclaimed, 0);
        assert!(
            store.head(&snap_path).await.is_ok(),
            "a snapshot covering unflushed state must survive"
        );

        // Flush drains the covered rows into SSTs: the snapshot is stale now.
        session.flush(person_schema()).await.unwrap();

        // min_age guard still applies.
        let young = sweep_orphans(&ms, u64::MAX, Duration::from_secs(86_400), 4, true)
            .await
            .unwrap();
        assert_eq!(young.memtable_snapshots_reclaimed, 0);
        assert!(store.head(&snap_path).await.is_ok());

        // Dry run: counted, not deleted.
        let dry = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, false)
            .await
            .unwrap();
        assert_eq!(dry.memtable_snapshots_reclaimed, 1);
        assert!(dry.memtable_snapshot_bytes_freed > 0);
        assert!(store.head(&snap_path).await.is_ok());

        // Real run: the stale snapshot is reclaimed.
        let real = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(real.memtable_snapshots_reclaimed, 1);
        assert!(
            store.head(&snap_path).await.is_err(),
            "the superseded snapshot must be reclaimed"
        );

        // Idempotent.
        let again = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(again.memtable_snapshots_reclaimed, 0);
    }

    /// A retention pin lease (`manifest/pins/`, written by a running backup)
    /// holds the sweep's horizon at the pinned version: bodies only that
    /// version references survive a concurrent compaction + sweep, and the
    /// same sweep reclaims them once the lease is released.
    #[tokio::test]
    async fn sweep_honours_an_unexpired_pin_lease_until_released() {
        let store = make_store();
        let paths = make_paths("janitor-pin-honoured");
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let base = ms.bootstrap(Uuid::now_v7()).await.unwrap();
        let fence = WriterFence::new(base.manifest.epoch);
        let schema = person_schema();

        // Two L0 flushes, then a compaction: the L0 bodies stay referenced
        // only by versions strictly below current — exactly the closure a
        // backup pinned at the pre-compaction version is still copying.
        let m1 = flush_one_node(&ms, &fence, &base, &schema, sorted_node_id(1), "A", 1).await;
        let m2 = flush_one_node(&ms, &fence, &m1, &schema, sorted_node_id(2), "B", 2).await;
        let pinned_version = m2.manifest.version;
        let pinned_bodies: Vec<String> = m2.manifest.ssts.iter().map(|s| s.path.clone()).collect();
        assert_eq!(pinned_bodies.len(), 2);
        let out = compact_l0_to_l1(&ms, &fence, &m2, &schema).await.unwrap();
        assert_eq!(out.source_ssts_removed, 2);

        let body_path = |rel: &str| {
            object_store::path::Path::from(format!("{}/{}", paths.namespace_prefix().as_ref(), rel))
        };

        // Pin at the pre-compaction version, as copy_namespace_snapshot does.
        let pin = RetentionPin::acquire(
            store.clone(),
            &paths,
            pinned_version,
            Duration::from_secs(600),
        )
        .await
        .unwrap();

        // No in-process reader is pinned (horizon clamps to current): only
        // the lease protects the pinned closure.
        let held = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(held.pins_honoured, 1);
        assert_eq!(held.expired_pins_reclaimed, 0);
        assert_eq!(held.orphans_found, 0, "the pinned closure is not orphaned");
        for rel in &pinned_bodies {
            assert!(
                store.head(&body_path(rel)).await.is_ok(),
                "pinned L0 body must survive the sweep: {rel}"
            );
        }
        assert!(
            store
                .head(&paths.manifest_version(pinned_version))
                .await
                .is_ok(),
            "the pinned manifest body must survive"
        );
        assert!(
            store.head(pin.path()).await.is_ok(),
            "an unexpired lease must not be deleted by the sweep"
        );

        // Release (the backup finished): the same sweep reclaims the closure.
        pin.release().await.unwrap();
        let released = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(released.pins_honoured, 0);
        assert!(
            released.orphans_found >= 2,
            "the compacted-away L0 bodies become reclaimable once unpinned"
        );
        for rel in &pinned_bodies {
            assert!(
                store.head(&body_path(rel)).await.is_err(),
                "unpinned L0 body must be reclaimed: {rel}"
            );
        }
        assert!(
            store
                .head(&paths.manifest_version(pinned_version))
                .await
                .is_err(),
            "the pinned manifest snapshot is reclaimed after release"
        );
    }

    /// An expired lease pins nothing: the sweep ignores it for the horizon
    /// and reclaims the lease object itself, so a crashed backup cannot pin
    /// the namespace forever. An undecodable body under `pins/` names no
    /// version, pins nothing, and is left alone.
    #[tokio::test]
    async fn sweep_ignores_and_reclaims_expired_pin_leases() {
        let store = make_store();
        let paths = make_paths("janitor-pin-expired");
        let (mut session, commits) = session_with_commits(&store, &paths, &["Ada"]).await;
        let (v_commit, seq) = commits[0];
        session.flush(person_schema()).await.unwrap();
        drop(session);

        let ms = ManifestStore::new(store.clone(), paths.clone());

        // A live lease at the commit version keeps its WAL segment alive even
        // though the flush retired it from every later manifest.
        let lease_path = paths.pin_object("backup-1");
        let live = PinLease {
            version: v_commit,
            expires_at_unix: chrono::Utc::now().timestamp() + 3600,
            scope: PinScope::Floor,
        };
        store
            .put(
                &lease_path,
                PutPayload::from(serde_json::to_vec(&live).unwrap()),
            )
            .await
            .unwrap();
        let held = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(held.pins_honoured, 1);
        assert_eq!(held.wal_segments_reclaimed, 0);
        assert!(store.head(&paths.wal_segment(seq)).await.is_ok());
        assert!(store.head(&lease_path).await.is_ok());

        // The holder crashed and the lease expired. Plant garbage alongside.
        let expired = PinLease {
            version: v_commit,
            expires_at_unix: chrono::Utc::now().timestamp() - 3600,
            scope: PinScope::Floor,
        };
        store
            .put(
                &lease_path,
                PutPayload::from(serde_json::to_vec(&expired).unwrap()),
            )
            .await
            .unwrap();
        let garbage_path = paths.pin_object("not-a-lease");
        store
            .put(
                &garbage_path,
                PutPayload::from(Bytes::from_static(b"not json")),
            )
            .await
            .unwrap();

        // Dry run: the expired lease no longer holds the horizon (the dead
        // segment is a candidate) and is itself a reclaim candidate — but
        // nothing is deleted.
        let dry = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, false)
            .await
            .unwrap();
        assert_eq!(dry.pins_honoured, 0);
        assert_eq!(dry.expired_pins_reclaimed, 1);
        assert_eq!(dry.wal_segments_reclaimed, 1);
        assert!(
            store.head(&lease_path).await.is_ok(),
            "dry run must not delete the expired lease"
        );
        assert!(store.head(&paths.wal_segment(seq)).await.is_ok());

        // Real run: the expired lease and the dead segment are reclaimed; the
        // undecodable object is not ours to judge and survives.
        let real = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(real.expired_pins_reclaimed, 1);
        assert_eq!(real.wal_segments_reclaimed, 1);
        assert!(
            store.head(&lease_path).await.is_err(),
            "the expired lease must be reclaimed"
        );
        assert!(store.head(&paths.wal_segment(seq)).await.is_err());
        assert!(store.head(&garbage_path).await.is_ok());

        // Idempotent.
        let again = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(again.expired_pins_reclaimed, 0);
    }

    /// Reports every listed object as `age` older than it really is, so a
    /// test can drive the sweep's age guards without waiting for them.
    #[derive(Debug)]
    struct AgedStore {
        inner: Arc<dyn ObjectStore>,
        age: chrono::Duration,
        /// Age only objects whose path contains this; `None` ages all.
        only: Option<&'static str>,
    }

    impl std::fmt::Display for AgedStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "AgedStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for AgedStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            use futures::StreamExt;
            let age = self.age;
            let only = self.only;
            self.inner
                .list(prefix)
                .map(move |meta| {
                    meta.map(|mut meta| {
                        if only.is_none_or(|part| meta.location.as_ref().contains(part)) {
                            meta.last_modified -= age;
                        }
                        meta
                    })
                })
                .boxed()
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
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

    /// The superseded fast path. Every object below is two hours old and the
    /// sweep runs with the 24 h `min_age`: WAL segments a flush retired, L0
    /// bodies a compaction merged away and the manifest versions that
    /// referenced them were all installed once, so they are reclaimed under
    /// the 1 h superseded grace, while an object no manifest version ever
    /// referenced (it could be an upload whose CAS has not landed) still waits
    /// out `min_age`. A version pinned by an in-process reader (the horizon)
    /// or by a retention lease keeps its whole closure.
    #[tokio::test]
    async fn sweep_reclaims_superseded_objects_after_the_short_grace_while_orphans_wait() {
        let store: Arc<dyn ObjectStore> = Arc::new(AgedStore {
            inner: make_store(),
            age: chrono::Duration::hours(2),
            only: None,
        });
        let paths = make_paths("janitor-superseded");
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let abs = |rel: &str| {
            object_store::path::Path::from(format!("{}/{}", paths.namespace_prefix().as_ref(), rel))
        };

        // Two commits (two WAL segments), a flush, one more commit + flush:
        // two L0 bodies; then a compaction merges them into one L1 body.
        let (mut session, commits) = session_with_commits(&store, &paths, &["A", "B"]).await;
        session.flush(person_schema()).await.unwrap();
        session
            .upsert_node("Person", sorted_node_id(3), &node_record("C"))
            .unwrap();
        session.commit_batch().await.unwrap();
        session.flush(person_schema()).await.unwrap();
        let pre_compaction = ms.load_current().await.unwrap().manifest;
        let l0_objects: Vec<String> = pre_compaction
            .ssts
            .iter()
            .flat_map(descriptor_object_paths)
            .collect();
        assert!(l0_objects.len() >= 2);
        session.compact_l0(&person_schema()).await.unwrap();
        let current = ms.load_current().await.unwrap().manifest;
        let live_now = manifest_object_paths(&current);
        assert!(
            l0_objects.iter().all(|p| !live_now.contains(p)),
            "the compaction must supersede every L0 object"
        );
        let wal_seqs: Vec<u64> = commits.iter().map(|(_, seq)| *seq).collect();

        // An object no manifest version ever referenced.
        let orphan = paths.sst_object(0, "planted-orphan.parquet");
        store
            .put(&orphan, PutPayload::from(Bytes::from_static(b"orphan")))
            .await
            .unwrap();

        // 1. A reader pinned at the pre-compaction version (the horizon): the
        // flushed WAL segments are superseded and go, the L0 closure stays.
        let pinned = sweep_orphans(
            &ms,
            pre_compaction.version,
            Duration::from_secs(86_400),
            4,
            true,
        )
        .await
        .unwrap();
        for seq in &wal_seqs {
            assert!(
                store.head(&paths.wal_segment(*seq)).await.is_err(),
                "flushed WAL segment {seq} must be reclaimed under the short grace: {pinned:?}"
            );
        }
        for rel in &l0_objects {
            assert!(
                store.head(&abs(rel)).await.is_ok(),
                "the horizon-pinned version keeps {rel}"
            );
        }
        assert!(store
            .head(&paths.manifest_version(pre_compaction.version))
            .await
            .is_ok());

        // 2. The same closure held by a retention lease instead.
        let pin = RetentionPin::acquire(
            store.clone(),
            &paths,
            pre_compaction.version,
            Duration::from_secs(600),
        )
        .await
        .unwrap();
        sweep_orphans(&ms, u64::MAX, Duration::from_secs(86_400), 4, true)
            .await
            .unwrap();
        for rel in &l0_objects {
            assert!(
                store.head(&abs(rel)).await.is_ok(),
                "the lease-pinned version keeps {rel}"
            );
        }

        // 3. Released: the merged-away L0 objects and every retired manifest
        // version go; the never-referenced orphan still waits for min_age.
        pin.release().await.unwrap();
        let released = sweep_orphans(&ms, u64::MAX, Duration::from_secs(86_400), 4, true)
            .await
            .unwrap();
        for rel in &l0_objects {
            assert!(
                store.head(&abs(rel)).await.is_err(),
                "superseded {rel} must be reclaimed under the short grace: {released:?}"
            );
        }
        for version in 0..current.version {
            assert!(
                store.head(&paths.manifest_version(version)).await.is_err(),
                "retired manifest v{version} must be reclaimed: {released:?}"
            );
        }
        assert!(
            store.head(&orphan).await.is_ok(),
            "a never-referenced object waits out min_age"
        );
        assert!(released.skipped_too_young >= 1, "{released:?}");
        assert!(
            released.superseded_reclaimed >= l0_objects.len(),
            "{released:?}"
        );
        assert!(released.retired_versions_loaded > 0, "{released:?}");
        assert!(!released.exact_window);
        assert!(pinned.superseded_reclaimed >= wal_seqs.len(), "{pinned:?}");

        // The current version still reads every row.
        let rows = session.snapshot().scan_label("Person").await.unwrap();
        assert_eq!(rows.len(), 3);
    }

    /// The restore point window by write time keeps every object written
    /// since it opened, garbage included; the exact window keeps exactly
    /// what its versions reference. A compaction input merged away inside
    /// the window is still referenced by an in-window version and stays in
    /// both modes; an upload no version ever referenced is reclaimed only by
    /// the exact sweep. A missing version inside the window leaves its
    /// closure unproven, so the sweep falls back to keeping by write time.
    #[tokio::test]
    async fn exact_window_reclaims_garbage_written_inside_the_window() {
        let store: Arc<dyn ObjectStore> = Arc::new(AgedStore {
            inner: make_store(),
            age: chrono::Duration::hours(2),
            only: None,
        });
        let paths = make_paths("janitor-exact-window");
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let abs = |rel: &str| {
            object_store::path::Path::from(format!("{}/{}", paths.namespace_prefix().as_ref(), rel))
        };
        let (mut session, commits) = session_with_commits(&store, &paths, &["A", "B"]).await;
        let window_floor = commits[0].0;
        session.flush(person_schema()).await.unwrap();
        session
            .upsert_node("Person", sorted_node_id(3), &node_record("C"))
            .unwrap();
        session.commit_batch().await.unwrap();
        session.flush(person_schema()).await.unwrap();
        let l0_objects: Vec<String> = ms
            .load_current()
            .await
            .unwrap()
            .manifest
            .ssts
            .iter()
            .flat_map(descriptor_object_paths)
            .collect();
        session.compact_l0(&person_schema()).await.unwrap();
        let current = ms.load_current().await.unwrap().manifest.version;
        assert!(current > window_floor + 2);

        // The window opened three hours ago at the first commit.
        let lease = PinLease {
            version: window_floor,
            expires_at_unix: chrono::Utc::now().timestamp() + 3600,
            scope: PinScope::Window {
                since: chrono::Utc::now() - chrono::Duration::hours(3),
            },
        };
        store
            .put(
                &paths.pin_object("restore-points"),
                PutPayload::from(serde_json::to_vec(&lease).unwrap()),
            )
            .await
            .unwrap();
        let orphan = paths.sst_object(0, "abandoned-output.parquet");
        store
            .put(&orphan, PutPayload::from(Bytes::from_static(b"abandoned")))
            .await
            .unwrap();
        let options = |exact_window| SweepOptions {
            exact_window,
            ..SweepOptions::new(u64::MAX, Duration::from_secs(3600), 4, true)
        };

        // By write time the window keeps the abandoned upload.
        let by_time = sweep_orphans_with(&ms, options(false)).await.unwrap();
        assert!(!by_time.exact_window);
        assert!(by_time.restore_window_retained >= 1, "{by_time:?}");
        assert_eq!(by_time.orphans_found, 0, "{by_time:?}");
        assert!(store.head(&orphan).await.is_ok());

        // Exact: the abandoned upload goes, the in-window history stays.
        let exact = sweep_orphans_with(&ms, options(true)).await.unwrap();
        assert!(exact.exact_window, "{exact:?}");
        assert_eq!(exact.restore_window_retained, 0, "{exact:?}");
        assert_eq!(exact.orphans_found, 1, "{exact:?}");
        assert!(
            exact.live_versions_loaded as u64 >= current - window_floor,
            "{exact:?}"
        );
        assert!(store.head(&orphan).await.is_err());
        for rel in &l0_objects {
            assert!(
                store.head(&abs(rel)).await.is_ok(),
                "an in-window version still references {rel}"
            );
        }
        for version in window_floor..=current {
            assert!(store.head(&paths.manifest_version(version)).await.is_ok());
        }
        assert!(exact.store_sst_bytes >= exact.live_sst_bytes);
        assert!(exact.live_sst_bytes > 0);

        // A version missing inside the window: back to keeping by write time.
        store
            .delete(&paths.manifest_version(window_floor + 1))
            .await
            .unwrap();
        store
            .put(&orphan, PutPayload::from(Bytes::from_static(b"abandoned")))
            .await
            .unwrap();
        let fallback = sweep_orphans_with(&ms, options(true)).await.unwrap();
        assert!(!fallback.exact_window, "{fallback:?}");
        assert!(store.head(&orphan).await.is_ok());
        for rel in &l0_objects {
            assert!(store.head(&abs(rel)).await.is_ok());
        }

        let rows = session.snapshot().scan_label("Person").await.unwrap();
        assert_eq!(rows.len(), 3);
    }

    /// Snapshot staleness follows the exact CURRENT WAL closure, not an SST
    /// high-water or retention horizon. Versioned readers recover from their
    /// retained WAL objects; the single overwritten snapshot is only a
    /// current-writer cache.
    #[tokio::test]
    async fn sweep_reclaims_snapshot_with_stale_wal_binding_despite_old_horizon() {
        let store = make_store();
        let paths = make_paths("janitor-snap-horizon");
        let (mut session, _) = session_with_commits(&store, &paths, &["Ada"]).await;
        // First flush: retained version v_f has no WAL.
        let v_f = session
            .flush(person_schema())
            .await
            .unwrap()
            .committed
            .manifest
            .version;
        // Second row: snapshot binds its commit WAL, then flush clears that
        // closure from the current manifest.
        session
            .upsert_node("Person", sorted_node_id(2), &node_record("Bob"))
            .unwrap();
        session.commit_batch().await.unwrap();
        session.write_memtable_snapshot_now().await.unwrap();
        session.flush(person_schema()).await.unwrap();
        let snap_path = paths.memtable_snapshot();

        let ms = ManifestStore::new(store.clone(), paths.clone());
        let pinned = sweep_orphans(&ms, v_f, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(
            pinned.memtable_snapshots_reclaimed, 1,
            "a stale current-writer cache is not retained by an old manifest horizon"
        );
        assert!(store.head(&snap_path).await.is_err());

        let free = sweep_orphans(&ms, u64::MAX, Duration::from_secs(0), 4, true)
            .await
            .unwrap();
        assert_eq!(free.memtable_snapshots_reclaimed, 0);
        assert!(store.head(&snap_path).await.is_err());
    }

    // ---- engine deletion guards (G2, G3, G4, report classes) ----

    /// Delegating store that counts deletions and, on the `lease_at`-th one,
    /// first writes a retention lease (a backup or clone that starts while
    /// the sweep deletes), or from the `fail_from`-th one on fails every
    /// deletion (an object-store outage mid-pass).
    #[derive(Debug)]
    struct HookStore {
        inner: Arc<dyn ObjectStore>,
        deletes: Arc<std::sync::atomic::AtomicUsize>,
        lease_at: Option<(usize, object_store::path::Path, Bytes)>,
        fail_from: Option<usize>,
        /// From this deletion on, delete the object and then report a
        /// failure (an unknown outcome: the request timed out after the
        /// store applied it).
        lost_ack_from: Option<usize>,
    }

    impl HookStore {
        fn new(inner: Arc<dyn ObjectStore>) -> Self {
            Self {
                inner,
                deletes: Default::default(),
                lease_at: None,
                fail_from: None,
                lost_ack_from: None,
            }
        }
    }

    impl std::fmt::Display for HookStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "HookStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for HookStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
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
            use futures::StreamExt;
            let inner = self.inner.clone();
            let deletes = self.deletes.clone();
            let lease = self.lease_at.clone();
            let fail_from = self.fail_from;
            let lost_ack_from = self.lost_ack_from;
            locations
                .then(move |location| {
                    let inner = inner.clone();
                    let deletes = deletes.clone();
                    let lease = lease.clone();
                    async move {
                        let location = location?;
                        let n = deletes.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                        if fail_from.is_some_and(|k| n >= k) {
                            return Err(object_store::Error::Generic {
                                store: "hook",
                                source: "injected delete failure".into(),
                            });
                        }
                        if let Some((at, path, body)) = &lease {
                            if *at == n {
                                inner.put(path, PutPayload::from(body.clone())).await?;
                            }
                        }
                        inner.delete(&location).await?;
                        if lost_ack_from.is_some_and(|k| n >= k) {
                            return Err(object_store::Error::Generic {
                                store: "hook",
                                source: "injected lost delete acknowledgement".into(),
                            });
                        }
                        Ok(location)
                    }
                })
                .boxed()
        }
    }

    /// A sweep beside compaction steps ([`SweepOptions::in_flight`]) keeps
    /// what they read and write: the closure of every step's basis version
    /// (below the horizon, otherwise superseded) and its manifest body, every
    /// `sst/` object younger than the oldest step (an upload not installed
    /// yet), and every `build/` object. A true orphan older than the steps
    /// still goes. Once no step is in flight, the next sweep reclaims what
    /// they kept. A basis version whose body is missing aborts the pass
    /// before anything is deleted.
    #[tokio::test]
    async fn a_sweep_beside_compaction_steps_keeps_what_they_read_and_write() {
        let store: Arc<dyn ObjectStore> = Arc::new(AgedStore {
            inner: make_store(),
            age: chrono::Duration::hours(2),
            only: Some("planted-"),
        });
        let paths = make_paths("janitor-beside-steps");
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let abs = |rel: &str| {
            object_store::path::Path::from(format!("{}/{}", paths.namespace_prefix().as_ref(), rel))
        };

        // Two L0 bodies, the basis a step read; then a compaction merges
        // them away, so nothing at or above the horizon references them.
        let (mut session, _) = session_with_commits(&store, &paths, &["A", "B"]).await;
        session.flush(person_schema()).await.unwrap();
        session
            .upsert_node("Person", sorted_node_id(3), &node_record("C"))
            .unwrap();
        session.commit_batch().await.unwrap();
        session.flush(person_schema()).await.unwrap();
        let basis = ms.load_current().await.unwrap().manifest;
        let inputs: Vec<String> = basis
            .ssts
            .iter()
            .flat_map(descriptor_object_paths)
            .collect();
        assert!(inputs.len() >= 2);
        session.compact_l0(&person_schema()).await.unwrap();
        let current = ms.load_current().await.unwrap().manifest;
        assert!(inputs
            .iter()
            .all(|rel| !manifest_object_paths(&current).contains(rel)));

        // A step's upload, not installed yet; a true orphan (two hours old);
        // a resumable build's chunk.
        let output = paths.sst_object(1, "step-output.parquet");
        let orphan = paths.sst_object(0, "planted-orphan.parquet");
        let chunk = paths.build_chunk("planted-job", "chunk-0");
        for path in [&output, &orphan, &chunk] {
            store
                .put(path, PutPayload::from(Bytes::from_static(b"body")))
                .await
                .unwrap();
        }

        // The tightest guards: anything unprotected is reclaimable now.
        let opts = SweepOptions {
            superseded_min_age: Duration::ZERO,
            ..SweepOptions::new(u64::MAX, Duration::ZERO, 4, true)
        };
        let unprotected = sweep_orphans_with(
            &ms,
            SweepOptions {
                delete: false,
                ..opts
            },
        )
        .await
        .unwrap();
        assert!(
            unprotected.superseded_reclaimed >= inputs.len()
                && unprotected.orphans_found >= inputs.len() + 2
                && unprotected.build_objects_reclaimed >= 1,
            "without the steps every one of them is reclaimable: {unprotected:?}"
        );

        // Beside one step whose basis is the pre-compaction version and
        // which started ten minutes ago.
        let mut steps = InFlightSteps::new(Duration::from_secs(600));
        assert!(steps.keep_version(basis.version));
        assert!(steps.keep_version(basis.version), "the same version twice");
        assert_eq!(steps.versions(), &[basis.version]);
        let beside = sweep_orphans_with(
            &ms,
            SweepOptions {
                in_flight: Some(steps),
                ..opts
            },
        )
        .await
        .unwrap();
        for rel in &inputs {
            assert!(
                store.head(&abs(rel)).await.is_ok(),
                "{rel}, read by a step in flight, was deleted: {beside:?}"
            );
        }
        assert!(store
            .head(&paths.manifest_version(basis.version))
            .await
            .is_ok());
        assert!(
            store.head(&output).await.is_ok(),
            "a step's upload was deleted"
        );
        assert!(
            store.head(&chunk).await.is_ok(),
            "a build object was deleted"
        );
        assert!(
            store.head(&orphan).await.is_err(),
            "a true orphan older than every step must go: {beside:?}"
        );
        assert_eq!(beside.in_flight_versions_kept, 1, "{beside:?}");
        assert!(beside.skipped_in_flight >= 1, "{beside:?}");
        assert!(beside
            .classes
            .iter()
            .any(|class| class.reason == "in_flight" && class.objects >= 1));

        // A basis version whose body is gone: the pass cannot know what the
        // step reads, so it deletes nothing.
        let orphan2 = paths.sst_object(0, "planted-orphan-2.parquet");
        store
            .put(&orphan2, PutPayload::from(Bytes::from_static(b"body")))
            .await
            .unwrap();
        let mut gone = None;
        for version in (0..basis.version).rev() {
            if store.head(&paths.manifest_version(version)).await.is_err() {
                gone = Some(version);
                break;
            }
        }
        let gone = gone.expect("an older body was reclaimed");
        let mut missing = InFlightSteps::new(Duration::from_secs(600));
        missing.keep_version(gone);
        let refused = sweep_orphans_with(
            &ms,
            SweepOptions {
                in_flight: Some(missing),
                ..opts
            },
        )
        .await;
        assert!(refused.is_err(), "{refused:?}");
        assert!(store.head(&orphan2).await.is_ok());

        // The steps have ended: what they kept goes.
        let after = sweep_orphans_with(&ms, opts).await.unwrap();
        for rel in &inputs {
            assert!(
                store.head(&abs(rel)).await.is_err(),
                "{rel} must be reclaimed once no step reads it: {after:?}"
            );
        }
        for path in [&output, &chunk, &orphan2] {
            assert!(store.head(path).await.is_err(), "{path}: {after:?}");
        }
        let rows = session.snapshot().scan_label("Person").await.unwrap();
        assert_eq!(rows.len(), 3);
    }

    /// Plant `n` unreferenced SST objects (orphans of failed uploads).
    async fn plant_orphans(store: &Arc<dyn ObjectStore>, paths: &NamespacePaths, n: usize) {
        for i in 0..n {
            store
                .put(
                    &paths.sst_object(0, &format!("{i:04}-orphan-Person.parquet")),
                    PutPayload::from(Bytes::from_static(b"abandoned upload")),
                )
                .await
                .unwrap();
        }
    }

    async fn orphans_left(store: &Arc<dyn ObjectStore>, paths: &NamespacePaths) -> usize {
        store
            .list(Some(&paths.sst_dir(0)))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .filter(|meta| meta.location.as_ref().contains("-orphan-"))
            .count()
    }

    fn point_lease(version: u64, ttl_secs: i64) -> Bytes {
        scoped_lease(version, ttl_secs, PinScope::Point)
    }

    fn scoped_lease(version: u64, ttl_secs: i64, scope: PinScope) -> Bytes {
        Bytes::from(
            serde_json::to_vec(&PinLease {
                version,
                expires_at_unix: chrono::Utc::now().timestamp() + ttl_secs,
                scope,
            })
            .unwrap(),
        )
    }

    /// Review rW1011-1: a pass with a deadline stops deleting once it has
    /// passed, deletes only what it would have deleted anyway, and later
    /// passes reclaim the rest. Nothing live is deleted and no row is lost.
    #[tokio::test]
    async fn a_pass_stops_at_its_deadline_and_the_next_one_resumes() {
        let inner = make_store();
        let paths = make_paths("janitor-deadline");
        let (mut session, _) = session_with_commits(&inner, &paths, &["Ada", "Bob", "Cy"]).await;
        session.flush(person_schema()).await.unwrap();
        let live = manifest_object_paths(session.current_manifest());
        drop(session);
        plant_orphans(&inner, &paths, 25).await;
        let ms = ManifestStore::new(inner.clone(), paths.clone());
        let options = SweepOptions {
            // Already passed: the pass stops after its first batch of
            // deletions.
            deadline: Some(std::time::Instant::now()),
            ..SweepOptions::new(u64::MAX, Duration::ZERO, 4, true)
        };
        let first = sweep_orphans_with(&ms, options).await.unwrap();
        assert!(first.stopped_by_budget, "{first:?}");
        assert!(!first.aborted_by_pin, "{first:?}");
        assert_eq!(first.orphans_deleted, DEADLINE_DELETE_BATCH, "{first:?}");
        assert_eq!(
            orphans_left(&inner, &paths).await,
            25 - DEADLINE_DELETE_BATCH
        );
        // Each further pass makes progress; the last one is not stopped.
        let mut passes = 1;
        loop {
            let report = sweep_orphans_with(
                &ms,
                SweepOptions {
                    deadline: Some(std::time::Instant::now()),
                    ..options
                },
            )
            .await
            .unwrap();
            passes += 1;
            assert!(passes < 200, "the passes make no progress");
            if !report.stopped_by_budget {
                break;
            }
        }
        assert_eq!(orphans_left(&inner, &paths).await, 0);
        let listed: HashSet<String> = inner
            .list(Some(&paths.namespace_prefix()))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .map(|meta| meta.location.as_ref().to_string())
            .collect();
        let prefix = paths.namespace_prefix();
        for rel in &live {
            assert!(
                listed.contains(&format!("{}/{rel}", prefix.as_ref())),
                "live object {rel} was deleted"
            );
        }
        let reopened = WriterSession::open(inner.clone(), paths.clone())
            .await
            .unwrap();
        assert_eq!(
            reopened
                .snapshot()
                .scan_label("Person")
                .await
                .unwrap()
                .len(),
            3,
            "every row survives"
        );
        // A pass without a deadline is unchanged: no budget stop.
        let full = sweep_orphans_with(&ms, SweepOptions::new(u64::MAX, Duration::ZERO, 4, true))
            .await
            .unwrap();
        assert!(!full.stopped_by_budget, "{full:?}");
    }

    /// Delegating store that delays every deletion and every manifest body
    /// GET, and counts how many deletions run at once.
    #[derive(Debug)]
    struct SlowStore {
        inner: Arc<dyn ObjectStore>,
        delete_delay: Duration,
        manifest_get_delay: Duration,
        deletes_in_flight: Arc<std::sync::atomic::AtomicUsize>,
        most_deletes_in_flight: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl SlowStore {
        fn new(inner: Arc<dyn ObjectStore>, delete_delay: Duration, get_delay: Duration) -> Self {
            Self {
                inner,
                delete_delay,
                manifest_get_delay: get_delay,
                deletes_in_flight: Default::default(),
                most_deletes_in_flight: Default::default(),
            }
        }
    }

    impl std::fmt::Display for SlowStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "SlowStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for SlowStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if location.as_ref().contains("/manifest/v") {
                tokio::time::sleep(self.manifest_get_delay).await;
            }
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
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
            use futures::StreamExt;
            use std::sync::atomic::Ordering;
            let inner = self.inner.clone();
            let delay = self.delete_delay;
            let in_flight = self.deletes_in_flight.clone();
            let most = self.most_deletes_in_flight.clone();
            locations
                .then(move |location| {
                    let inner = inner.clone();
                    let in_flight = in_flight.clone();
                    let most = most.clone();
                    async move {
                        let location = location?;
                        let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                        most.fetch_max(now, Ordering::SeqCst);
                        tokio::time::sleep(delay).await;
                        let result = inner.delete(&location).await;
                        in_flight.fetch_sub(1, Ordering::SeqCst);
                        result.map(|()| location)
                    }
                })
                .boxed()
        }
    }

    /// Every object `live` names is still in the store, and the namespace
    /// reopens with `rows` Person rows.
    async fn assert_nothing_live_lost(
        store: &Arc<dyn ObjectStore>,
        paths: &NamespacePaths,
        live: &HashSet<String>,
        rows: usize,
    ) {
        let listed: HashSet<String> = store
            .list(Some(&paths.namespace_prefix()))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .map(|meta| meta.location.as_ref().to_string())
            .collect();
        let prefix = paths.namespace_prefix();
        for rel in live {
            assert!(
                listed.contains(&format!("{}/{rel}", prefix.as_ref())),
                "live object {rel} was deleted"
            );
        }
        let reopened = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        assert_eq!(
            reopened
                .snapshot()
                .scan_label("Person")
                .await
                .unwrap()
                .len(),
            rows,
            "every row survives"
        );
    }

    /// Review rW1011-1 (measured): one deletion at a time against a store
    /// 30 ms away, a sweep's 5 s budget between two compaction passes
    /// deleted 30-70 objects, so it never caught up under load. A pass with
    /// a deadline runs its deletions in concurrent batches (at most
    /// `DEADLINE_DELETE_BATCH`); one without a deadline still deletes one
    /// object at a time. Both delete exactly the same objects, and no live
    /// object or row is lost.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pass_with_a_deadline_deletes_in_concurrent_batches() {
        let mut reports = Vec::new();
        for deadline in [None, Some(Duration::from_secs(120))] {
            let inner = make_store();
            let paths = make_paths("janitor-batches");
            let (mut session, _) =
                session_with_commits(&inner, &paths, &["Ada", "Bob", "Cy"]).await;
            session.flush(person_schema()).await.unwrap();
            let live = manifest_object_paths(session.current_manifest());
            drop(session);
            plant_orphans(&inner, &paths, 40).await;
            let slow = Arc::new(SlowStore::new(
                inner.clone(),
                Duration::from_millis(20),
                Duration::ZERO,
            ));
            let slow_store: Arc<dyn ObjectStore> = slow.clone();
            let ms = ManifestStore::new(slow_store, paths.clone());
            let report = sweep_orphans_with(
                &ms,
                SweepOptions {
                    deadline: deadline.map(|budget| std::time::Instant::now() + budget),
                    ..SweepOptions::new(u64::MAX, Duration::ZERO, 4, true)
                },
            )
            .await
            .unwrap();
            assert!(!report.stopped_by_budget, "{report:?}");
            assert_eq!(orphans_left(&inner, &paths).await, 0, "{report:?}");
            let most = slow
                .most_deletes_in_flight
                .load(std::sync::atomic::Ordering::SeqCst);
            match deadline {
                None => assert_eq!(most, 1, "a pass without a deadline deletes one at a time"),
                Some(_) => assert!(
                    (2..=DEADLINE_DELETE_BATCH).contains(&most),
                    "a pass with a deadline runs {most} deletions at once"
                ),
            }
            assert_nothing_live_lost(&inner, &paths, &live, 3).await;
            reports.push(report);
        }
        assert_eq!(reports[0].orphans_deleted, reports[1].orphans_deleted);
        assert_eq!(
            reports[0].wal_segments_reclaimed,
            reports[1].wal_segments_reclaimed
        );
        assert_eq!(
            reports[0].manifest_snapshots_reclaimed,
            reports[1].manifest_snapshots_reclaimed
        );
        assert_eq!(reports[0].bytes_freed, reports[1].bytes_freed);
    }

    /// Review rW1011-1: a pass with a deadline starts no retired-manifest
    /// load past the middle of its budget (the oldest always loads), says
    /// so with `stopped_by_budget`, and the passes after it load the rest.
    /// No live object or row is lost.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pass_with_a_deadline_stops_loading_retired_versions_at_half_its_budget() {
        let inner = make_store();
        let paths = make_paths("janitor-load-budget");
        let names: Vec<String> = (0..48).map(|i| format!("p{i}")).collect();
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let (mut session, _) = session_with_commits(&inner, &paths, &name_refs).await;
        session.flush(person_schema()).await.unwrap();
        let live = manifest_object_paths(session.current_manifest());
        drop(session);
        // Only the superseded fast path may reclaim anything here.
        let options = SweepOptions {
            superseded_min_age: Duration::ZERO,
            ..SweepOptions::new(u64::MAX, Duration::from_secs(3600), 4, true)
        };
        let plain = ManifestStore::new(inner.clone(), paths.clone());
        let would = sweep_orphans_with(
            &plain,
            SweepOptions {
                delete: false,
                ..options
            },
        )
        .await
        .unwrap();
        assert!(would.retired_versions_loaded >= 40, "{would:?}");

        // Every manifest body GET takes 100 ms; 8 load at once.
        let slow: Arc<dyn ObjectStore> = Arc::new(SlowStore::new(
            inner.clone(),
            Duration::ZERO,
            Duration::from_millis(100),
        ));
        let ms = ManifestStore::new(slow, paths.clone());
        let budget = Duration::from_millis(400);
        let first = sweep_orphans_with(
            &ms,
            SweepOptions {
                deadline: Some(std::time::Instant::now() + budget),
                ..options
            },
        )
        .await
        .unwrap();
        assert!(first.retired_versions_loaded >= 1, "{first:?}");
        assert!(
            first.retired_versions_loaded < would.retired_versions_loaded,
            "{first:?}"
        );
        assert!(first.stopped_by_budget, "{first:?}");
        let mut loaded = first.retired_versions_loaded;
        let mut passes = 1;
        loop {
            let report = sweep_orphans_with(
                &ms,
                SweepOptions {
                    deadline: Some(std::time::Instant::now() + budget),
                    ..options
                },
            )
            .await
            .unwrap();
            passes += 1;
            assert!(passes < 100, "the passes make no progress");
            loaded += report.retired_versions_loaded;
            if !report.stopped_by_budget {
                break;
            }
        }
        assert!(loaded >= would.retired_versions_loaded, "loaded {loaded}");
        let after = sweep_orphans_with(
            &plain,
            SweepOptions {
                delete: false,
                ..options
            },
        )
        .await
        .unwrap();
        assert_eq!(after.retired_versions_loaded, 0, "{after:?}");
        assert_nothing_live_lost(&inner, &paths, &live, 48).await;
    }

    /// Review rW1011-1: a pass loads at most `max_retired_versions` retired
    /// manifests, the oldest first, and reclaims only what those prove
    /// superseded; later passes load the next ones. No row is lost.
    #[tokio::test]
    async fn a_pass_loads_at_most_its_retired_version_budget() {
        let inner = make_store();
        let paths = make_paths("janitor-retired-budget");
        let (mut session, _) =
            session_with_commits(&inner, &paths, &["Ada", "Bob", "Cy", "Dee"]).await;
        session.flush(person_schema()).await.unwrap();
        let live = manifest_object_paths(session.current_manifest());
        drop(session);
        let ms = ManifestStore::new(inner.clone(), paths.clone());
        // Only the superseded fast path may reclaim anything here.
        let options = SweepOptions {
            superseded_min_age: Duration::ZERO,
            max_retired_versions: 1,
            ..SweepOptions::new(u64::MAX, Duration::from_secs(3600), 4, true)
        };
        let unlimited = SweepOptions {
            delete: false,
            max_retired_versions: 0,
            ..options
        };
        let would = sweep_orphans_with(&ms, unlimited).await.unwrap();
        assert!(would.retired_versions_loaded > 1, "{would:?}");
        let first = sweep_orphans_with(&ms, options).await.unwrap();
        assert_eq!(first.retired_versions_loaded, 1, "{first:?}");
        let mut passes = 1;
        loop {
            let report = sweep_orphans_with(&ms, options).await.unwrap();
            passes += 1;
            assert!(passes < 50, "the passes make no progress");
            if report.retired_versions_loaded == 0 {
                break;
            }
        }
        let after = sweep_orphans_with(&ms, unlimited).await.unwrap();
        assert_eq!(after.retired_versions_loaded, 0, "{after:?}");
        let listed: HashSet<String> = inner
            .list(Some(&paths.namespace_prefix()))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .map(|meta| meta.location.as_ref().to_string())
            .collect();
        let prefix = paths.namespace_prefix();
        for rel in &live {
            assert!(
                listed.contains(&format!("{}/{rel}", prefix.as_ref())),
                "live object {rel} was deleted"
            );
        }
        let reopened = WriterSession::open(inner.clone(), paths.clone())
            .await
            .unwrap();
        assert_eq!(
            reopened
                .snapshot()
                .scan_label("Person")
                .await
                .unwrap()
                .len(),
            4,
            "every row survives"
        );
    }

    /// G4: a backup (Point lease below the horizon) that starts while a long
    /// pass is deleting stops the pass at the next re-check, and the next
    /// pass, with the lease in view, completes. With the periodic re-check
    /// off (the 3.6.0 rule: one check before the first delete) the same
    /// sequence deletes straight through the new lease.
    #[tokio::test]
    async fn a_lease_that_lands_mid_deletion_stops_the_pass() {
        for every in [10usize, 0] {
            let inner = make_store();
            let paths = make_paths(&format!("janitor-recheck-{every}"));
            let (session, _) = session_with_commits(&inner, &paths, &["Ada", "Bob", "Cy"]).await;
            drop(session);
            plant_orphans(&inner, &paths, 25).await;
            let mut hook = HookStore::new(inner.clone());
            hook.lease_at = Some((5, paths.pin_object("clone-mid-pass"), point_lease(1, 900)));
            let store: Arc<dyn ObjectStore> = Arc::new(hook);
            let ms = ManifestStore::new(store.clone(), paths.clone());
            let options = SweepOptions {
                pin_recheck_every: every,
                ..SweepOptions::new(u64::MAX, Duration::ZERO, 4, true)
            };
            let report = sweep_orphans_with(&ms, options).await.unwrap();
            if every == 0 {
                assert!(!report.aborted_by_pin, "{report:?}");
                assert_eq!(orphans_left(&inner, &paths).await, 0);
                continue;
            }
            assert!(report.aborted_by_pin, "{report:?}");
            assert_eq!(report.pin_rechecks, 1);
            assert_eq!(
                report.orphans_deleted, 10,
                "the pass stops at the first re-check after the lease"
            );
            assert_eq!(orphans_left(&inner, &paths).await, 15);
            assert!(
                inner.head(&paths.manifest_version(1)).await.is_ok(),
                "nothing below the new lease is touched after it landed"
            );
            // The next pass honours the lease and finishes the orphans.
            let next = sweep_orphans_with(&ms, options).await.unwrap();
            assert!(!next.aborted_by_pin, "{next:?}");
            assert_eq!(next.pins_honoured, 1);
            assert_eq!(orphans_left(&inner, &paths).await, 0);
            assert!(inner.head(&paths.manifest_version(1)).await.is_ok());
        }
    }

    /// Failure injection: the store starts failing deletions part-way. The
    /// pass errors out having deleted a prefix (each deletion stands on its
    /// own), and the next pass resumes and completes: the sweep is
    /// idempotent and resumable.
    #[tokio::test]
    async fn a_pass_that_fails_mid_deletion_resumes_on_the_next() {
        let inner = make_store();
        let paths = make_paths("janitor-delete-fails");
        let (session, _) = session_with_commits(&inner, &paths, &["Ada", "Bob"]).await;
        drop(session);
        plant_orphans(&inner, &paths, 12).await;
        let mut hook = HookStore::new(inner.clone());
        hook.fail_from = Some(8);
        let failing: Arc<dyn ObjectStore> = Arc::new(hook);
        let options = SweepOptions::new(u64::MAX, Duration::ZERO, 4, true);
        let err = sweep_orphans_with(&ManifestStore::new(failing, paths.clone()), options)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("injected"), "{err}");
        assert_eq!(orphans_left(&inner, &paths).await, 5);
        let healthy = ManifestStore::new(inner.clone(), paths.clone());
        let resumed = sweep_orphans_with(&healthy, options).await.unwrap();
        assert_eq!(resumed.orphans_deleted, 5);
        assert_eq!(orphans_left(&inner, &paths).await, 0);
        // The namespace is intact.
        let reopened = WriterSession::open(inner.clone(), paths.clone())
            .await
            .unwrap();
        assert_eq!(
            reopened
                .snapshot()
                .scan_label("Person")
                .await
                .unwrap()
                .len(),
            2
        );
        let again = sweep_orphans_with(&healthy, options).await.unwrap();
        assert_eq!(again.orphans_deleted, 0);
    }

    /// G2 (storage half): ages and lease expiry are judged against the time
    /// the caller passes. A pass that judged them by a host clock two days
    /// fast voids a running backup's 15-minute lease and ages a fresh upload
    /// past the 24 h guard; the same pass at the store's time keeps both.
    #[tokio::test]
    async fn ages_and_lease_expiry_follow_the_time_the_pass_is_given() {
        let store = make_store();
        let paths = make_paths("janitor-store-time");
        let (session, _) = session_with_commits(&store, &paths, &["Ada", "Bob"]).await;
        drop(session);
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let lease_path = paths.pin_object("backup-running");
        let fresh = paths.sst_object(0, "fresh-upload-Person.parquet");
        let plant = || async {
            store
                .put(&lease_path, PutPayload::from(point_lease(1, 900)))
                .await
                .unwrap();
            store
                .put(&fresh, PutPayload::from(Bytes::from_static(b"in-flight")))
                .await
                .unwrap();
        };
        let day = Duration::from_secs(86_400);
        let at = |now| SweepOptions {
            now: Some(now),
            ..SweepOptions::new(u64::MAX, day, 4, true)
        };

        plant().await;
        let store_time = sweep_orphans_with(&ms, at(chrono::Utc::now()))
            .await
            .unwrap();
        assert_eq!(store_time.pins_honoured, 1);
        assert_eq!(store_time.expired_pins_reclaimed, 0);
        assert_eq!(store_time.orphans_deleted, 0);
        assert!(store.head(&lease_path).await.is_ok());
        assert!(store.head(&fresh).await.is_ok());

        // What the probe prevents: a fast host clock judging the same objects.
        let fast = sweep_orphans_with(&ms, at(chrono::Utc::now() + chrono::Duration::days(2)))
            .await
            .unwrap();
        assert_eq!(fast.expired_pins_reclaimed, 1, "{fast:?}");
        assert!(store.head(&lease_path).await.is_err());
        assert!(store.head(&fresh).await.is_err());
    }

    /// The report shape a dry run is compared with an offline inventory
    /// classification by: every listed object lands in exactly one
    /// (family, action, reason) row, a dry run and the real pass after it
    /// classify identically, and the reclaim rows add up to the bytes the
    /// pass frees. `.pidx` objects split by their sibling `.bin`.
    #[tokio::test]
    async fn the_report_classifies_every_object_by_family_and_reason() {
        let store = make_store();
        let paths = make_paths("janitor-classes");
        let (mut session, _) = session_with_commits(&store, &paths, &["Ada", "Bob"]).await;
        session.flush(person_schema()).await.unwrap();
        drop(session);
        // Canonical SST names (`<32 hex id>-<kind>...`): the classifier
        // matches exact layouts only.
        let sst = |c: char, rest: &str| format!("{}-{rest}", c.to_string().repeat(32));
        for name in [
            sst('a', "nodes-P.eqidx_name.pidx"),
            sst('a', "nodes-P.eqidx_name.bin"),
            sst('b', "nodes-P.eqidx_name.pidx"),
            sst('c', "nodes-P.eqtix_a+b.pidx"),
            sst('d', "edges-fwd-T.rixidx_since.pidx"),
            sst('e', "nodes.labelidx.pidx"),
            sst('f', "nodes.nloc2"),
            "gg-orphan.parquet".to_string(),
        ] {
            store
                .put(
                    &paths.sst_object(0, &name),
                    PutPayload::from(Bytes::from_static(b"0123456789")),
                )
                .await
                .unwrap();
        }
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let listed: Vec<object_store::ObjectMeta> = store
            .list(Some(&paths.namespace_prefix()))
            .try_collect()
            .await
            .unwrap();
        let options = SweepOptions::new(u64::MAX, Duration::ZERO, 4, false);
        let dry = sweep_orphans_with(&ms, options).await.unwrap();
        let classified: u64 = dry.classes.iter().map(|c| c.objects).sum();
        assert_eq!(classified as usize, listed.len(), "{:#?}", dry.classes);
        let row = |family: &str, reason: &str| {
            dry.classes
                .iter()
                .find(|c| c.family == family && c.reason == reason)
                .map_or(0, |c| c.objects)
        };
        // aa (.bin sibling) and ff are accelerators; bb, cc, dd, ee are
        // primary bodies and count as `sst`.
        assert_eq!(row("sst_accelerator", "orphan"), 2, "{:#?}", dry.classes);
        assert!(row("sst", "orphan") >= 6, "{:#?}", dry.classes);
        assert!(row("sst", "live") >= 1);
        assert!(row("wal", "superseded") + row("wal", "orphan") >= 1);
        assert!(row("manifest_body", "retained") >= 1);
        let (_, reclaim_bytes) = dry.class_total("reclaim", None);
        assert_eq!(
            reclaim_bytes,
            dry.bytes_freed
                + dry.wal_bytes_freed
                + dry.manifest_bytes_freed
                + dry.pointer_bytes_freed
                + dry.memtable_snapshot_bytes_freed
                + dry.build_bytes_freed,
            "{:#?}",
            dry.classes
        );
        let real = sweep_orphans_with(
            &ms,
            SweepOptions {
                delete: true,
                ..options
            },
        )
        .await
        .unwrap();
        let mut dry_rows = dry.classes.clone();
        let mut real_rows = real.classes.clone();
        dry_rows.sort_by_key(|c| (c.family, c.action, c.reason));
        real_rows.sort_by_key(|c| (c.family, c.action, c.reason));
        assert_eq!(dry_rows, real_rows);
        assert!(store
            .head(&paths.sst_object(0, "gg-orphan.parquet"))
            .await
            .is_err());
    }

    /// G3: an interrupted flush (its SSTs, side-cars and manifest body are
    /// written, its pointer is not) whose sweep removed one side-car before
    /// the body is not adopted by the next writer claim: the body is dropped,
    /// the namespace opens on the previous version and still serves every
    /// row from its WAL. With every side-car present it is adopted.
    #[tokio::test]
    async fn an_interrupted_flush_missing_a_side_car_is_not_adopted() {
        // Learn the side-cars one flush writes.
        let probe_store = make_store();
        let probe_paths = make_paths("janitor-orphan-probe");
        let (mut session, _) =
            session_with_commits(&probe_store, &probe_paths, &["Ada", "Bob", "Cy"]).await;
        let base_paths = manifest_object_paths(session.current_manifest());
        session.flush(person_schema()).await.unwrap();
        let victims: Vec<String> = session
            .current_manifest()
            .ssts
            .iter()
            .filter(|sst| !base_paths.contains(&sst.path))
            .flat_map(|sst| {
                let body = sst.path.clone();
                descriptor_object_paths(sst)
                    .into_iter()
                    .filter(move |path| *path != body)
            })
            .collect();
        drop(session);
        assert!(
            victims.len() >= 2,
            "the flush wrote side-cars (bloom, index): {victims:?}"
        );

        let side_cars = |orphan: &crate::manifest::Manifest, base: &HashSet<String>| {
            orphan
                .ssts
                .iter()
                .filter(|sst| !base.contains(&sst.path))
                .flat_map(|sst| {
                    let body = sst.path.clone();
                    descriptor_object_paths(sst)
                        .into_iter()
                        .filter(move |path| *path != body)
                })
                .collect::<Vec<_>>()
        };
        for victim_index in (0..victims.len()).map(Some).chain(std::iter::once(None)) {
            let store = make_store();
            let paths = make_paths("janitor-orphan-sidecar");
            let (mut session, _) =
                session_with_commits(&store, &paths, &["Ada", "Bob", "Cy"]).await;
            let base_version = session.current_manifest().version;
            let base_objects = manifest_object_paths(session.current_manifest());
            let advisory = store
                .get(&paths.current_pointer())
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            session.flush(person_schema()).await.unwrap();
            let orphan = session.current_manifest().clone();
            drop(session);
            assert_eq!(orphan.version, base_version + 1);
            // Un-publish the flush: no pointer, advisory back on the base.
            store
                .delete(&paths.pointer_version(orphan.version))
                .await
                .unwrap();
            store
                .put(&paths.current_pointer(), PutPayload::from(advisory))
                .await
                .unwrap();
            let victim = victim_index.map(|i| side_cars(&orphan, &base_objects)[i].clone());
            if let Some(victim) = &victim {
                let path = object_store::path::Path::from(format!(
                    "{}/{}",
                    paths.namespace_prefix().as_ref(),
                    victim
                ));
                store.delete(&path).await.unwrap();
                crate::range_cache::forget_create_only_head(&store, &path);
            }

            let reopened = WriterSession::open(store.clone(), paths.clone())
                .await
                .unwrap();
            let adopted = reopened
                .current_manifest()
                .ssts
                .iter()
                .any(|sst| orphan.ssts.iter().any(|o| o.path == sst.path));
            assert_eq!(
                adopted,
                victim.is_none(),
                "victim {victim:?}: adopted={adopted}"
            );
            let rows = reopened.snapshot().scan_label("Person").await.unwrap();
            assert_eq!(rows.len(), 3, "victim {victim:?}");
            for name in ["Ada", "Bob", "Cy"] {
                assert!(
                    rows.iter()
                        .any(|row| row.properties.get("name") == Some(&Value::Str(name.into()))),
                    "victim {victim:?}: {name} missing"
                );
            }
        }
    }

    /// G4 with a lagging follower: a reader session (Floor lease at an old
    /// version) that registers while a long pass deletes stops the pass at
    /// the next re-check, and nothing at or above its floor is touched
    /// afterwards. Without the periodic re-check the pass runs on.
    #[tokio::test]
    async fn a_follower_floor_lease_that_lands_mid_deletion_stops_the_pass() {
        for every in [7usize, 0] {
            let inner = make_store();
            let paths = make_paths(&format!("janitor-floor-recheck-{every}"));
            let (session, commits) =
                session_with_commits(&inner, &paths, &["Ada", "Bob", "Cy"]).await;
            drop(session);
            plant_orphans(&inner, &paths, 30).await;
            let mut hook = HookStore::new(inner.clone());
            hook.lease_at = Some((
                3,
                paths.pin_object("follower-lagging"),
                scoped_lease(commits[0].0, 900, PinScope::Floor),
            ));
            let store: Arc<dyn ObjectStore> = Arc::new(hook);
            let ms = ManifestStore::new(store.clone(), paths.clone());
            let options = SweepOptions {
                pin_recheck_every: every,
                ..SweepOptions::new(u64::MAX, Duration::ZERO, 4, true)
            };
            let report = sweep_orphans_with(&ms, options).await.unwrap();
            assert_eq!(report.aborted_by_pin, every != 0, "{report:?}");
            if every == 0 {
                assert_eq!(orphans_left(&inner, &paths).await, 0);
                continue;
            }
            assert_eq!(report.orphans_deleted, 7, "{report:?}");
            assert_eq!(orphans_left(&inner, &paths).await, 23);
            for (version, _) in &commits {
                assert!(
                    inner.head(&paths.manifest_version(*version)).await.is_ok(),
                    "v{version} at or above the follower's floor"
                );
            }
        }
    }

    /// Failure injection, unknown outcomes: from the 4th deletion on the
    /// store applies each delete and then reports a failure (the request
    /// timed out after it landed). The pass stops at the first one, the
    /// next pass finds those objects already gone and completes, and the
    /// namespace is intact.
    #[tokio::test]
    async fn deletions_with_lost_acknowledgements_resume_cleanly() {
        let inner = make_store();
        let paths = make_paths("janitor-lost-acks");
        let (session, _) = session_with_commits(&inner, &paths, &["Ada", "Bob"]).await;
        drop(session);
        plant_orphans(&inner, &paths, 10).await;
        let mut hook = HookStore::new(inner.clone());
        hook.lost_ack_from = Some(4);
        let flaky: Arc<dyn ObjectStore> = Arc::new(hook);
        let options = SweepOptions::new(u64::MAX, Duration::ZERO, 4, true);
        let err = sweep_orphans_with(&ManifestStore::new(flaky, paths.clone()), options)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("lost delete"), "{err}");
        assert_eq!(orphans_left(&inner, &paths).await, 6, "the 4th landed");
        let healthy = ManifestStore::new(inner.clone(), paths.clone());
        let resumed = sweep_orphans_with(&healthy, options).await.unwrap();
        assert_eq!(resumed.orphans_deleted, 6);
        assert_eq!(orphans_left(&inner, &paths).await, 0);
        let reopened = WriterSession::open(inner.clone(), paths.clone())
            .await
            .unwrap();
        assert_eq!(
            reopened
                .snapshot()
                .scan_label("Person")
                .await
                .unwrap()
                .len(),
            2
        );
    }

    /// Two cleaners at once (an admin sweep racing a periodic one, or a
    /// fenced writer's last pass racing its successor's): both passes
    /// succeed, every orphan is gone, a running backup's lease and every
    /// object it pins survive, and the namespace reads back whole.
    #[tokio::test]
    async fn two_cleaners_at_once_are_idempotent() {
        let store = make_store();
        let paths = make_paths("janitor-two-cleaners");
        let (mut session, _) = session_with_commits(&store, &paths, &["Ada", "Bob"]).await;
        session.flush(person_schema()).await.unwrap();
        drop(session);
        let lease_path = paths.pin_object("backup-running");
        store
            .put(&lease_path, PutPayload::from(point_lease(1, 900)))
            .await
            .unwrap();
        plant_orphans(&store, &paths, 40).await;
        let options = SweepOptions {
            now: Some(chrono::Utc::now()),
            pin_recheck_every: 5,
            ..SweepOptions::new(u64::MAX, Duration::ZERO, 4, true)
        };
        let ms_a = ManifestStore::new(store.clone(), paths.clone());
        let ms_b = ManifestStore::new(store.clone(), paths.clone());
        let (a, b) = tokio::join!(
            sweep_orphans_with(&ms_a, options),
            sweep_orphans_with(&ms_b, options)
        );
        let (a, b) = (a.unwrap(), b.unwrap());
        assert!(!a.aborted_by_pin && !b.aborted_by_pin, "{a:?} {b:?}");
        assert!(a.orphans_deleted + b.orphans_deleted >= 40);
        assert_eq!(orphans_left(&store, &paths).await, 0);
        assert!(store.head(&lease_path).await.is_ok());
        assert!(store.head(&paths.manifest_version(1)).await.is_ok());
        let reopened = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        assert_eq!(
            reopened
                .snapshot()
                .scan_label("Person")
                .await
                .unwrap()
                .len(),
            2
        );
    }
}

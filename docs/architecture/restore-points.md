# Restore points (point-in-time backup)

## What it gives you

Every durable change to a namespace (a commit, a flush, a compaction, a DDL
statement) publishes an immutable manifest version stamped with its
`created_at`. A version is a complete description of the namespace at that
moment: its SSTs and side-cars plus the WAL segments not yet flushed into
them. The namespace's state at an instant `T` is therefore the newest version
committed at or before `T`, and copying that version's closure reproduces the
namespace row for row as it was at `T`, whatever was written, deleted,
flushed or compacted afterwards.

With `NAMIDB_RESTORE_POINT_RETENTION` set, the server keeps every version of
the last `retention` and everything those versions reference:

- `GET /v0/admin/restore-points` lists the window (`earliest`, `latest`, and
  pages of points, newest first).
- `POST /v0/admin/backup` with `as_of` (an RFC 3339 instant or a manifest
  version) copies the namespace exactly as it was then. Restoring that backup
  into a new namespace (`POST /:namespace/v0/admin/restore`, or `namidb
  restore`) completes a point-in-time restore.

The HTTP contract is in [`crates/namidb-server/README.md`](../../crates/namidb-server/README.md).
Without retention, the window is just the current version.

## How history is kept

Normally the orphan sweep (`janitor.rs`) reclaims a manifest version, and
every object only it references, once no reader needs it and the version has
been superseded for `NAMIDB_SWEEP_SUPERSEDED_MIN_AGE` (an object no version
ever referenced waits `NAMIDB_SWEEP_MIN_AGE` instead). Retention pins (`pin.rs`) are how a reader
outside the process holds history back. Each lease now has a scope:

| Scope | Holder | The sweep keeps |
|---|---|---|
| `floor` (default, and how older releases read every lease) | readers | every version from the lease's version to current, and everything they reference |
| `point` | a running backup | exactly the lease's version and its closure |
| `window` | the restore point window | every manifest body from the lease's version up, that version's closure, and every SST, side-car and WAL object written since the window opened (less `min_age`) |

The window is one lease per namespace, `manifest/pins/restore-points.json`.
Its version is the window's **floor**: the newest version committed at or
before `now - retention`, the state at the start of the window. The writer's
maintenance loop refreshes it before each sweep (`refresh_restore_point_lease`
in `restore_point.rs`), finding the new floor by binary search over the
retained manifests, so the floor only moves forward and the refresh costs
`O(log commits)` manifest reads.

Why keeping by write time is exact: an object that a version inside the
window references is either in the floor version's closure, or was first
referenced by a later version, and so uploaded after the floor committed
(less the upload-to-commit window that `min_age` already bounds for every
sweep), because a manifest never re-adds an object an earlier version
dropped. That lets the sweep honour a window of any number of versions by
loading one extra manifest, instead of loading every version in the window
on every sweep. A backup of an old point pins only that version (`point`),
for the same reason.

The price of keeping by write time is that orphans written inside the window
(failed uploads, abandoned compaction outputs) stay until the window moves
past them. `POST /v0/admin/sweep` with `"exact_window": true` runs the sweep
in exact mode (`SweepOptions::exact_window`): the live set is the union of
every version in the window, read one batch at a time, and only `min_age`
protects objects that no version references.

The lease expires `retention + max(2 × compaction interval, 15 min)` after
each refresh. If the writer stops refreshing it (the process stops, the
namespace is evicted, or retention is turned off without a release), every
point it protected has aged out of the window by the time it expires. On
refresh only an unexpired lease is trusted: once a lease lapses a sweep may
already have reclaimed history, so the window restarts at the current version
and fills up from there. It also starts empty the first time retention is
turned on. Setting the retention back to `0` deletes the lease when the
maintenance loop next starts.

Mixing releases is safe: an older janitor reads a `point` or `window` lease
as a `floor`, which keeps strictly more (it is only slower, since it loads
every version above the floor). A scope this build does not know is read as a
`floor` for the same reason.

## Deletion guards

Every rule above compares a time the writer computes with times the object
store assigned, and assumes the namespace's writer is the one deleting. The
maintenance loop and `POST /v0/admin/sweep` check both before they refresh
the window or delete anything. The guards only ever make deletion rarer, so
they are on by default:

| Guard | Rule | Setting (default) |
| --- | --- | --- |
| Writer claim | An admin sweep waits up to 60 s for this engine's writer claim (a deferred claim finishes in the background after the open) and otherwise answers `503 {"error":"writer_not_claimed"}`. With the claim it refreshes the window before it sweeps. The maintenance loop already waited for the claim. | always on |
| Clock probe | Each maintenance cycle and each admin sweep first overwrites and HEADs `<namespace>/gc/clock-probe`; its `Last-Modified` is the store's time. When the store and the host differ by more than the allowed skew, or the probe fails, the cycle refreshes no window, deletes no expired lease and sweeps nothing (admin sweep: `503 clock_skew` / `clock_probe_failed`), and counts `namidb_sweep_skipped_clock_skew_total`. Otherwise the floor cutoff, lease expiry and every age guard are computed from the earlier of the store's time and the host's time, so no cutoff lands later than the host clock alone (3.6.0) put it. | `NAMIDB_SWEEP_MAX_CLOCK_SKEW` (`300s`; `0s` turns the probe off) |
| Pin re-check | Besides the re-check before the first deletion, a pass re-lists the pin leases every N deletions and stops (`aborted_by_pin`) when a backup, clone or point-in-time copy took a lease below its horizon meanwhile. | `NAMIDB_SWEEP_PIN_RECHECK_EVERY` (`1000`; `0` keeps only the first) |
| Orphan adoption | A writer claim adopts an interrupted commit (a manifest body without its pointer) only when every object its new SSTs reference (body, bloom, index side-cars, label index, locator, edge point index) is still there; otherwise the body is dropped and the namespace stays on the previous version, whose WAL still holds the rows. | always on |
| Backup copies | An optional accelerator that disappears between a copy's HEAD and its read is omitted (its descriptor cleared), as when it was absent; a destination failure still fails the copy. | always on |
| Open build sweep | The sweep of dead search index build jobs shortly after a namespace opens waits for the writer claim and the clock probe, and judges job ages and build leases at the same earlier time; refused, it deletes nothing until the next open (the periodic sweep reclaims dead jobs too). | as the clock probe |
| Sweep beside compaction steps | A periodic sweep that does not get the maintenance gate between two compaction steps within 5 s (counted inside `NAMIDB_SWEEP_IDLE_WAIT`) runs beside the steps in flight. Every step is registered from before it takes its basis to after it installed or discarded its uploads. Beside steps, the sweep keeps everything the basis manifest of each step in flight references, and that manifest body (a missing one stops the pass before any deletion); keeps every unreferenced `sst/` object younger than the oldest step in flight plus 15 minutes, a step's age being the larger of its monotonic age and its wall-clock age against the sweep's clock, so a forward host clock step on a local-disk store does not make its uploads look older than the step (it fixes its clock before it reads the steps, so a step registered later uploads after that clock); and leaves `build/` and thinning to a sweep that holds the gate. The window refresh between sweeps takes a per-namespace sweep slot, not the gate; every sweep takes the slot too. | `NAMIDB_SWEEP_BESIDE_STEPS` (on; `0` waits for the gate without a bound) |
| Sweep cadence | The periodic sweep runs on the first tick after a namespace opens and then every N ticks; the window lease (with its clock probe) is still refreshed every tick. Each sweep LISTs `manifest/`, `sst/`, `wal/`, `build/` and `manifest/pins/` in full, so N cuts those LIST requests by N and delays reclaim by at most N intervals. | `NAMIDB_SWEEP_EVERY_TICKS` (`1`) |

`gc/` is outside every prefix a sweep lists, in this release and the ones
before it, and a backup copies a manifest closure only, so the probe object
is invisible to older engines and to backups. Every window refresh (on
open, on each tick, before an admin sweep) holds the namespace's sweep
guard, so two refreshes that read the same lease never land out of order. Retention pin holders write
their lease expiry by their own clock: within the allowed skew a lease is
judged at most that much early or late, well inside its 15-minute TTL.

### The sweep report

`JanitorReport` (the admin sweep's JSON body, and the periodic sweep's log
line) carries `classes`: one row per family, action and reason with the
object count and bytes, filled in dry runs too, so a dry run
(`{"dry_run": true}`) can be compared with an offline classification of a
bucket inventory family by family. Families are `sst` (bodies and mandatory
side-cars), `sst_accelerator` (`.nloc2`, `.nloc`, `.npp`, `.epidx`, and an
`.eqidx_*` / `.idx_*` `.pidx` whose sibling `.bin` is listed), `sst_other`,
`wal`, `wal_other`, `manifest_body`, `manifest_pointer`, `manifest_other`,
`pin_lease`, `build` and `memtable_snapshot`; actions are `keep` and
`reclaim`; reasons name the rule (`live`, `restore_window`, `too_young`,
`retained`, `window_floor`, `point_pinned`, `superseded`, `orphan`,
`retired`, `expired`, and so on). The reclaim rows add up to the bytes the
pass frees. `clock_skew_secs` is the probe's measurement and `pin_rechecks`
the re-checks the pass ran.

## Storage cost

The window keeps everything the namespace writes during `retention + min_age`:

- **Manifest bodies:** one per commit. A body lists every SST, so its size
  grows with the namespace (a few KiB for a small namespace, more for one
  with thousands of SSTs). `commits in window × body size`. Since 3.7 a
  body merges adjacent proven-empty search event ranges and keeps only a
  64-byte prefix of text and binary statistics bounds, which removed the
  largest share of the bodies of namespaces with search indexes and many
  small flushes (see `docs/architecture/search-lsm.md`).
- **WAL segments:** one per commit (one per group with group commit), the
  size of the batch.
- **Flush outputs and superseded SSTs:** every L0 SST flushed in the window,
  and every SST a compaction in the window replaced, stay until they age out.
  For a namespace that keeps rewriting its data through compaction this is
  roughly `retention × ingest rate × compaction write amplification`.

The sweep logs `restore_window_retained` / `restore_window_bytes`
(`JanitorReport`) for the objects kept only for the window. Two second-order
costs: the sweep, and a writer's cold open, LIST the `manifest/` and `wal/`
prefixes, which grow with the number of commits kept; and every point listed
by `GET /v0/admin/restore-points` is one manifest read (since 3.7 a ranged
read of the body's first 4 KiB, where its version and commit time are, with
a fallback to the whole body). As a rule of thumb,
a namespace that ingests 1 GiB/day with a 7-day window and ~3× compaction
amplification keeps on the order of 20 GiB of history on top of its live data,
plus its manifests.

## Thin restore points (opt-in)

Inside the window every flush output and every SST a compaction replaced is
kept whole, including its range accelerators. A point-in-time copy of an old
version does not need those accelerators: `POST /v0/admin/backup` copies an
accelerator only when it is still there (and clears its descriptor
otherwise), and a reader falls back in place when one is missing. With
`NAMIDB_SWEEP_THIN_ACCELERATORS=1` the sweep reclaims the accelerators of
SSTs that only the window keeps, so a window costs about the bytes of the
SST bodies and their mandatory side-cars.

What it reclaims, and only for canonical SST names
(`<32 hex id>-<kind>...`) under a listed SST level:

| Family | Rebuilt from |
| --- | --- |
| `<id>-nodes.nloc2`, `<id>-nodes.nloc` (node locator) | the SST body |
| `<id>-nodes.npp` (node property pages) | the SST body |
| `<id>-edges-...epidx` (edge point index) | the edge CSR |
| `<id>-nodes-<label>.idx_<p>.pidx`, `...eqidx_<p>.pidx` (paged property index) | its sibling `.bin`, only when that `.bin` is listed in the same level and not reclaimed in the same pass |

It never reclaims a label index (`.labelidx.pidx`), a composite primary
(`.eqtix_*`), a relationship property index (`.rixidx_*`), a `.pidx`
without its `.bin` (with the legacy body capped or opted out the paged index
is the only copy), any object a manifest body names in a mandatory role
(body, bloom, primary index body, label index), any object of the current
version, of the version a backup, clone, point-in-time copy or index build
holds a lease on, or of a follower's floor lease.

It is a mark-then-delete pass:

1. The sweep writes the candidates of this pass into
   `<namespace>/gc/marks/<epoch>-<ms>-<seq>.json` (create-only; at most
   `NAMIDB_SWEEP_MAX_THIN_DELETES` paths per mark).
2. On a later pass, once a mark is older than the grace period (by the
   store's time), the sweep re-classifies each of its paths against the
   current manifests and leases. A path that became live again is skipped
   (`thin_skipped_live`), one that is no longer a candidate is dropped.
3. Before the first deletion it re-reads the retention leases and stops when
   one landed below the horizon; it re-reads them again every
   `NAMIDB_SWEEP_PIN_RECHECK_EVERY` deletions.
4. A mark is deleted after every path in it was deleted or dropped; a failed
   deletion keeps the mark and the next pass retries it. A mark that cannot
   be read is kept and counted (`thin_marks_corrupt`).

| Setting | Default |
| --- | --- |
| `--sweep-thin-accelerators` / `NAMIDB_SWEEP_THIN_ACCELERATORS` | off |
| `--sweep-thin-grace` / `NAMIDB_SWEEP_THIN_GRACE` | `1h` (at least `15m`) |
| `--sweep-max-thin-deletes` / `NAMIDB_SWEEP_MAX_THIN_DELETES` | `50000` per pass |

`POST /v0/admin/sweep` takes `"thin_accelerators": false` to skip thinning
for one pass and `"thin_accelerators": true` with `"dry_run": true` to see
what a pass would mark (`thin_candidates`, `thin_candidate_bytes`) on an
engine where the flag is off; a deleting sweep with `true` on such an engine
answers 400. The report's `sst_accelerator` / `reclaim` / `thinned` class
row counts what a pass deleted, and the metrics are
`namidb_sweep_thin_marked_total`, `namidb_sweep_thin_deleted_total`,
`namidb_sweep_thin_bytes_deleted_total` and
`namidb_sweep_thin_skipped_live_total`.

A point-in-time copy of a thinned version answers every query like one of
the unthinned version; its first queries are slower until a compaction
rewrites the copied SSTs with fresh accelerators. Thinning does not touch
the live version, so the namespace itself reads as before. `gc/marks/` is
outside every prefix a sweep or a backup lists, so engines before this
release ignore it, and a thinned bucket opens, reads, compacts, sweeps and
backs up on 3.6.0 (and on 3.5.5 in storage format 2) with the same answers
as on this release; a copy of a thinned point logs `edge point accelerator
unavailable; falling back to CSR` when it reads a missing edge point index,
until a compaction rewrites it. Turning the flag off stops new marks and deletions; existing marks
stay until a pass with the flag on handles them.

## Limits

- Restore points resolve to the newest version committed at or before the
  requested instant, by the writer's clock (`created_at`). Two versions
  committed in the same instant resolve to the newer.
- A backup at the very edge of the window can race the floor moving past
  it: the copy then fails with 409 (the pinned version was reclaimed) and a
  retry resolves the instant again.
- In multi-tenant mode a namespace's window advances only while it is open.

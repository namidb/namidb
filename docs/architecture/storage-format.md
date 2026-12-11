# Storage format versions and upgrades

## The stamp

Every manifest version records the storage format it was written in, as
`storage_format` in the manifest JSON:

```json
"storage_format": {
  "version": 2,
  "min_reader_version": 2,
  "min_writer_version": 2,
  "written_by": "namidb 3.4.0"
}
```

- `version` is the format of the release that committed this manifest
  version.
- `min_reader_version` is the oldest format a reader must support to read
  this version and everything it references.
- `min_writer_version` is the oldest format a writer must support to commit
  on top of it. A writer that does not know a field drops it when it
  re-serialises the manifest, so a release may need to keep older writers
  out even when it lets them read.
- `written_by` names the release, for operators.

Requirements only grow: a release that commits on top of a manifest written
by a newer one keeps the newer `min_reader_version` and `min_writer_version`.
The stamp is plain JSON in `manifest/v<N>.json`, so tools outside the engine
can read the format of a namespace without linking it: follow
`manifest/current.json` (or the highest `manifest/pointer/p<N>.json`) to the
manifest body and read `storage_format`; a missing field means 3.3.1 or
older wrote it. `GET /v0/version` reports both sides (3.7):
`namespace_storage_format` is the stamp of the namespace the server serves
(omitted on the multi-tenant server, where each namespace's `/v0/health`
carries it), `build_newest_storage_format` is the newest format the build
reads and writes, `build_writes_storage_format` the format a node SST it
writes now raises a namespace to (4 with key columns on, 2 with them off),
and `build_base_storage_format` the stamp it gives a namespace that uses no
feature format. The older `storage_format` field is that base format, a build
constant (2 in 3.7), not the namespace's format; it and
`newest_storage_format` are kept for older clients.

## Format numbers

| Format | Releases | Node SST layout |
|--------|----------|-----------------|
| 1 | 2.x | every ad-hoc property, embeddings included, in the `__overflow_json` text column; JSON exact records in `.nloc2` |
| 2 | 3.x | numeric arrays and byte strings in a binary `__binary_props` column; binary exact records |
| 3 | 3.6 | feature format, only once used: a full-text index with a language analyzer (since 3.8 also through `ALTER FULLTEXT INDEX`, from the commit that switches the index, not while the change is pending), parallel relationship rows or relationship-property index sidecars |
| 4 | 3.7 | feature format, only while present: a node SST whose property pages (`.npp`) carry typed key columns (property-page format 2, below) |

Manifests committed by 3.3.1 and older carry no stamp. For those the engine
infers the format from the data: format 2 when any WAL segment or node SST
needs a 3.x reader, format 1 when everything can still be read by 2.x, and
no format at all for a namespace with no data. Only node SSTs and the WAL
changed between 2.x and 3.x; edge SSTs did not.

## What each access does

| Access | Manifest needs a newer reader | Manifest needs a newer writer | Format 1 data, unstamped |
|--------|-------------------------------|-------------------------------|--------------------------|
| Read (`read_only=True`, `ReaderSession`, backup) | refused | allowed | allowed, nothing written |
| Python `Client(uri)` | refused | refused | refused, unless `upgrade=True` |
| Server, CLI, Rust `WriterSession::open` | refused (server: 409, `code: "unsupported_storage_format"`) | refused | opened; new writes use format 2 |

A refusal happens before anything is claimed or committed, so the namespace
is left exactly as it was. The errors are
`Error::NewerStorageFormat` and `Error::StorageFormatUpgradeRequired` in
Rust, and `namidb.StorageFormatError` in Python. The janitor loads manifests
through the same check, so a sweep never deletes objects of a manifest it
cannot read.

Opening never rewrites existing SSTs. With the upgrade allowed, the writer's
first claim stamps the manifest, and from then on everything it writes (WAL
segments, flushed and compacted SSTs) is in the current format. Old SSTs
keep their layout until a compaction merges them with newer data or the
migration below rewrites them.

## Upgrading a 2.x namespace

1. Take a backup with the release you are leaving, or with the new one:
   `namidb backup --from <uri> --to <backup-uri>`. Once anything is written
   in the new format, 2.x can no longer read the namespace, and going back
   means restoring that backup.
2. Open it with the new release. In Python, pass `upgrade=True` once; the
   stamp it writes records the upgrade and later opens need no flag.
3. Optionally rewrite the old node SSTs, so reads stop parsing embeddings
   out of JSON text:

   ```bash
   namidb migrate --store "file:///var/lib/namidb?ns=prod" --dry-run
   namidb migrate --store "file:///var/lib/namidb?ns=prod"
   ```

   or from Python:

   ```python
   client = namidb.Client(uri, upgrade=True)
   client.storage_format()          # what is there, and how much is 2.x
   client.migrate(progress=print)   # rewrite it
   ```

## The migration

`migrate` rewrites one 2.x node SST at a time:

1. The SST is read and written out again in the current layout with exactly
   the same rows: same ids, LSNs, labels and properties, tombstones kept,
   nothing merged or collected, at the same level and key range, with fresh
   sidecars (locator, property pages, label index, unique and equality
   indexes). Search indexes are untouched; their corpus does not change.
2. The new SST is read back from the object store and compared row by row
   with the old one. The rewrite stops with an error on any difference.
3. One manifest commit swaps the old SST for the new one, under the writer
   lock, exactly like a compaction install.

Each SST is its own commit, so a crash, an error or Ctrl-C leaves every SST
either fully migrated or untouched, never both or neither. Running
`migrate` again lists the SSTs still in the 2.x layout and continues with
those. The objects of an attempt that never committed, and the replaced
SSTs, are unreferenced garbage for the orphan sweep. Reads keep running
during a migration, and writes too: only the install of each SST takes the
writer lock. In Python a compaction (`compact()`, or the one `flush()`
triggers) also keeps running: the migration holds the compaction lock for
one SST at a time, so a compaction waits for at most that SST. Migration needs free space for one rewritten SST at a time on
top of the namespace.

The migration is explicit only. A compaction does not rewrite a lone,
fully compacted 2.x SST on its own: for a vector corpus of many gigabytes
that is an unplanned full rewrite, and it would also make the namespace
unreadable to 2.x as a side effect of a maintenance tick.

## Key columns in node property pages (format 4, 3.7)

Every node SST has a node-property page object (`<id>-nodes.npp`) that
holds each property of the SST's rows, property by property, as canonical
values in zstd pages keyed by the row's physical ordinal (property-page
format 1). Reading one small property of many nodes through it still walks a
32-byte row record and decodes a canonical value per cell. Property-page
format 2 adds a **key-column section** to the same object: for every
property whose non-null values in the SST are all of one small type, a typed
column addressed by physical ordinal.

### Layout

```text
header (192 B) | catalog | page index | payload pages | key-column section | footer (80 B)
key-column section = block 0 | block 1 | ... | directory
```

- **Kinds.** `Bool`, `I64`, `F64`, `Date`, `DateTime` (one little-endian
  u64 per value: 0/1, two's complement, IEEE-754 bits, days sign-extended,
  microseconds) and `Str` (UTF-8, at most 64 bytes per value). The kind
  numbers are the canonical value tags (1, 2, 3, 8, 9 and 4). A property
  with values of two kinds, a longer string, a list, map, vector or byte
  string anywhere in the SST gets no column; it keeps its pages, which every
  property keeps in any case.
- **Blocks.** One zstd frame per window of 65,536 physical ordinals that
  holds at least one cell of the property: a *present* bitmap (the node's
  property map has the key, an explicit `null` included), a *non-null*
  bitmap, then the non-null values in ordinal order (fixed kinds: 8 bytes
  each; strings: one u32 length each, then the bytes).
- **Directory.** Magic `NPPKCD01`, column count, block rows, then per column
  (ascending catalog property id) its kind, block count, present and
  non-null counts, and per block its window, offset, compressed and decoded
  lengths, the CRC32 of the frame, its present and non-null counts and, for
  numeric kinds, the minimum and maximum of its non-null values.
- **Header.** Format 2 sets the header's format to 2 and uses 28 bytes that
  are reserved (zero) in format 1: the section's offset and length, the
  directory's length and CRC32, and the column count. The header CRC covers
  them and the footer binds the header CRC and the object length, so a
  format-1 reader of this build and every later one validates the whole
  object as before.
- **Validation.** Opening a format-2 object reads and checks the directory
  (CRC, geometry, every count, kind and offset) and requires each column's
  present count to equal its property's cell count in the catalog. Loading a
  column checks each block's CRC, decoded length, bitmap counts (non-null
  rows are a subset of present rows; no cell past the SST's last row),
  string lengths and UTF-8, booleans, dates and the block min/max. A failure
  is an error, never a guess: the projected read then reads that property's
  pages instead.

A column is a copy of cells the property pages of the same object hold, and
the object is immutable with its SST, so a column can never be newer or
older than its SST's rows. Newer SSTs and the memtable shadow it exactly as
they shadow the SST's pages: the projected read reconciles versions (memtable
first, then the strictly highest LSN across SSTs, tombstones included) before
it reads any column.

### Versioning and compatibility

- **Reading.** This build reads property-page formats 1 and 2 and storage
  formats 1 to 4. A database written by any earlier release opens with no
  conversion step, and its format-1 objects are read as before.
- **Writing.** New node SSTs (flush, compaction, `migrate`) get format-2
  property pages by default. `NAMIDB_NODE_KEY_COLUMNS=0` writes format 1,
  byte for byte the layout 3.6 writes.
- **The stamp.** Format 4 is a feature format, like format 3: a manifest
  that references any node SST with format-2 property pages is stamped
  `version`, `min_reader_version` and `min_writer_version` 4, in the same
  commit that installs the SST (every commit raises the stamp from its
  contents). 3.6.x supports formats up to 3, so it refuses such a namespace
  before reading anything (a server started on it exits with
  `namespace was written in storage format 4 ... supports up to format 3`;
  a namespace opened on request answers `409`,
  `code: "unsupported_storage_format"`; Rust `Error::NewerStorageFormat`;
  Python `namidb.StorageFormatError`).
  Nothing in 3.6.x ever opens a format-2 object.
- **The way back.** When a commit leaves no SST with key columns (every SST
  rewritten with `NAMIDB_NODE_KEY_COLUMNS=0`), an exact `4/4/4` stamp is
  lowered to what the remaining contents need (format 2, or 3 if a format-3
  feature is in use or relationship-index or parallel-relationship sidecars
  outlive their feature), so 3.6.x opens the namespace again.
  `NAMIDB_STORAGE_FORMAT_RELAX=0` keeps the raise. Older manifest versions
  keep their own stamps: a restore point taken before the first key-column
  SST stays readable by 3.6.x.
- **Mixed states** are normal: SSTs with and without key columns coexist in
  one namespace, across flush, compaction, backup, restore, replicas and the
  orphan sweep, because the columns live inside the property-page object
  that each of those already handles as a unit. The compaction planner treats
  format 1 and 2 objects alike and never rewrites an SST only to change its
  format.

### Getting key columns into an existing database

Existing SSTs gain key columns when an ordinary compaction merges them. To
rewrite a whole namespace now (each SST read back and compared row by row
before its own commit, as described under **The migration**):

```bash
namidb migrate --store "file:///var/lib/namidb?ns=prod" --dry-run
namidb migrate --store "file:///var/lib/namidb?ns=prod"
```

or `client.migrate()` in Python. `migrate` rewrites every node SST whose
property pages are not in the format this process writes, so the same
command run with `NAMIDB_NODE_KEY_COLUMNS=0` rewrites the key columns away
(the way back to 3.6.x). `namidb migrate --dry-run` and
`client.storage_format()` (`key_column_node_ssts`, `rewrite_node_ssts`)
report how many SSTs carry key columns and how many would be rewritten.

### Reads

The projected point read (`NAMIDB_PROJECTED_NODE_READS`, used for the
endpoints of a hop whose consumer keeps only some properties) answers a
property from its key column when the SST has one: one ranged read and one
decode per column and SST, cached in the projected-read cache under its byte
budget (`NAMIDB_PROJECTED_READ_CACHE_MIB`), then a bitmap rank per row.
`NAMIDB_KEY_COLUMN_READS=0` reads the pages instead (the columns are still
written). The metric `namidb_key_column_loads_total` counts the columns
loaded into the cache.

## Optional sections inside an index object

Some index objects carry data that older releases neither need nor read.
Such additions do not change the storage format number, because every
release that reads the format still reads the object exactly as before.

### RaBitQ navigation codes in `NAMIVG05` vector bases (3.5.2)

A clustered vector base is laid out as magic, navigation pages, exact
pages, footer and trailer. Every `NAMIVG05` reader (3.4.x and later)
checks that each page block ends at or before the footer, reads only the
blocks the footer names, and finds the footer from the fixed-size trailer
at the end of the object. 3.5.2 writes an extra section in the space
between the last exact page and the footer:

```text
magic | nav pages | exact pages | RaBitQ page blocks | directory | locator | footer | trailer
```

- The footer and trailer are byte-for-byte what an older release writes
  for the same rows, so older readers serve the base through the int8
  navigation pages, as before.
- The 32-byte locator holds a magic, the directory's offset and length,
  the directory's CRC32, and a CRC32 of the locator itself. A reader looks
  for it only when the gap after the last page can hold it. It then
  validates the checksums and every block offset and length against the
  footer before using the section. A base with no section, or with one
  that does not validate, is served through the int8 pages.
- No manifest, descriptor or sidecar object changes. The section is part
  of the base object, so backup, restore and the orphan sweep handle it
  as part of that object.

A base written before 3.5.2 has no section. A 3.5.2 server that opens one
to serve a query marks it, and the Search-LSM planner then schedules the
base's normal rebuild. This rebuild has the same input bound (half the
cgroup memory limit) and the same one-at-a-time throttle as any other
vector base rebuild. Until the new base installs, the old base keeps
serving through its int8 pages. Rolling back to 3.5.1, 3.5.0 or 3.4.3
needs no action. Those releases read every base 3.5.2 wrote, ignore the
section, and do not rebuild the base because of it.

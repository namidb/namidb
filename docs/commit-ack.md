# One-round-trip commit (3.8, opt-in)

`NAMIDB_COMMIT_ACK` picks where a write statement's commit is acknowledged.

| value | acknowledged after | object-store round trips per commit |
|---|---|---|
| `pointer` (default) | the manifest pointer create, as in 3.7 | two, in sequence |
| `body` | the WAL segment and the manifest body | one |

Any other value stops the server at start-up, naming the variable.
`/v0/version` reports the active mode as `build_commit_ack`, and
`/v0/metrics` reports it as `namidb_commit_ack_mode{mode}`.

The setting is off by default. The crash and recovery tests pass (see
[Tests](#tests)), but the mode has not run under a long soak or on a real
cloud object store yet.

## The 3.7 commit

A commit makes two object-store round trips:

1. the WAL segment `wal/<seq>.wal` and the manifest body `manifest/v<N>.json`
   are PUT together;
2. then the pointer `manifest/pointer/p<N>.json` is created (create-only).
   Creating the pointer is what makes the commit durable and visible.

On S3-class stores each round trip costs about as much as the store's
latency, so a single connection writing one statement at a time pays about
two of them per statement.

## The body-acknowledged commit

With `NAMIDB_COMMIT_ACK=body` the commit is acknowledged as soon as round 1
lands. The pointer is still created, but off the acknowledgement path: it is
"owed". The next commit's first round waits for it alongside its own two PUTs.
So a writer that commits back to back still pays one round trip per commit.

Acknowledging at the body is safe for these reasons:

- **The body decides who owns the version.** Manifest bodies are create-only,
  and the bytes of pointer `p<N>` follow from body `v<N>` alone (version,
  epoch, path). Once this writer's body for `v<N>` exists, any pointer
  `p<N>` that is ever written names it.
- **A claim publishes what a dead writer owed.** A new writer's claim runs
  the stall repair (3.6). If a body's WAL segment also landed, with a matching
  checksum, the repair adopts the body and creates the same pointer. It deletes
  a body only if one of these holds, and none of them can hold for an
  acknowledged commit:
  - the body's WAL slot is empty (the repair fences the slot first);
  - the slot holds different bytes;
  - an SST the body adds is missing.

  So when a writer dies between the acknowledgement and its pointer, the
  write is not lost: the next start publishes the pointer.
- **An owed pointer is never undone.** In 3.7, a pointer create that
  definitely failed deletes its body and WAL segment. In body mode the owed
  pointer is retried instead: 8 attempts, with a pause that starts at 50 ms
  and doubles up to a 2 s cap. If it still cannot land, the session is
  poisoned: its next write fails with `commit_outcome_unknown` and the writer
  reopens. The next claim then publishes the pointer.
- **Zombie writers.** A fenced writer that still won the race to create the
  body made its commit durable in the same way, and the claimant adopts it.
  One that lost the race fails to create the body and acknowledges nothing,
  as in 3.7.

These invariants keep readers, followers and the repair unchanged:

- **One owed pointer per writer at most.** Every pointer create (a commit, a
  flush, a compaction install, a DDL, a claim) first waits for the owed one,
  so `p<N+1>` is never created before `p<N>`. The pointer family has no gaps,
  and the forward probes work as before.
- **At most two bodies are unpublished.** That is `v<N>` while its pointer is
  in flight and `v<N+1>` during its own first round. The repair loop of a
  claim (four passes) and a 3.7-style claim both handle that.
- **Other processes see a commit about one round trip after its
  acknowledgement**, when its pointer lands. This includes followers,
  replicas and a backup. The writer's own process sees it at once.
- **The janitor keeps unpublished bodies' objects.** Manifest bodies above the
  current pointer count as live whatever their age, so the WAL segments and
  SSTs they reference are kept.
- **Eviction and shutdown wait for the owed pointer.** When a multi-tenant
  server evicts a namespace, and when a single-tenant server shuts down
  (SIGTERM or Ctrl-C, after the HTTP and Bolt drains, for at most 3 s), the
  owed pointer is settled first, so other processes see the last
  acknowledged commit and the next open does not need the repair. After a
  crash, a kill, or a pointer that does not land within those 3 s, the next
  claim's repair publishes it.

## Storage format 5

While body mode is on, every manifest the writer commits is stamped storage
format 5. Releases that do not know an acknowledged commit can lack its
pointer (3.7 and older) refuse such a namespace. Without the stamp, they would
act on a pointer one commit behind.

Turning the setting off does not leave format 5 behind. A 3.8 writer started
with `NAMIDB_COMMIT_ACK=pointer` relaxes an exact 5/5/5 stamp back to what the
namespace's contents need, at its claim. At that point the claim's repair has
already published every body. `NAMIDB_STORAGE_FORMAT_RELAX=0` keeps the stamp.

### Rolling back to 3.7

3.7 refuses a namespace stamped format 5 (`409 unsupported_storage_format`;
nothing is lost, 3.8 still reads it). Before starting 3.7 on a store that a
3.8 server wrote with `NAMIDB_COMMIT_ACK=body`, relax the stamp of every
namespace:

1. Stop every 3.8 server (and replica) on the store.
2. Run the 3.8 binary once with the same store, in pointer mode
   (`NAMIDB_COMMIT_ACK` unset or `pointer`), with `--prepare-rollback`:

   ```
   namidb-server --store 's3://bucket/prefix?ns=prod' --prepare-rollback
   namidb-server --store 's3://bucket' --multi-tenant --prepare-rollback
   ```

   Give it the `--store` the servers ran with, and `--multi-tenant` exactly
   when they ran with it: a `--multi-tenant` server keeps every namespace
   at the top of the store (a path in an `s3://` URI is not used), while a
   single-tenant `s3://bucket?ns=prod` keeps its namespace under
   `tenants/prod`, so the step in the other mode finds no namespace
   (exit code 3, below).

   It does not start a server. Without `--multi-tenant` it handles the URI's
   namespace; with it, every namespace of the store, whether or not a
   request ever opened it. For each namespace it reads the stamps 3.7 would
   meet: the current manifest's, and those of any manifest body above the
   current pointer (a body-mode commit or claim whose pointer never landed
   because the server stopped or crashed; 3.7 reads such a body when it
   claims the namespace and refuses it if it is format 5, even when the
   pointer still names a format-2 manifest). Where one of them is exactly
   5/5/5, it claims the namespace with a pointer-mode writer and waits until
   the claim has finished: the claim's repair publishes every pointer body
   mode still owed, and the claim's own manifest carries the relaxed stamp.
   It then reads the stamps again and prints one line per namespace
   (`before`/`after` show the newest manifest 3.7 would read; `detail` lists
   bodies above the pointer):

   ```
   namespace=a before=5/5/5 after=2/2/2 action=relaxed
   namespace=c before=2/2/2 after=2/2/2 action=unchanged
   namespace=d before=5/5/5 after=2/2/2 action=relaxed detail="manifest bodies above the current pointer: v3 5/5/5"
   prepare-rollback: 3 namespaces, 2 relaxed, 0 still need format 5 or failed
   ```

   Exit code 0 means 3.7 can open every namespace listed. Exit code 2 means
   at least one line says `still_format_5` or `failed` (with a `detail`);
   fix the cause and run the step again. Exit code 3 means it found no
   namespace at all and checked nothing: without `--multi-tenant` the URI's
   `ns` has no manifest in that store, with it no top-level prefix of the
   store holds one (a wrong `--store`, a mistyped `ns=`, or an empty store).
   It prints `prepare-rollback: no namespace found: ...` on stderr; correct
   the URI and run the step again. Exit code 1 is an error before any
   namespace was checked (a malformed URI, a store that cannot be listed,
   or the refusal below). It refuses to run in body mode or
   with `NAMIDB_STORAGE_FORMAT_RELAX=0`, and running it again is harmless.
3. Start 3.7.

Do not start 3.8 in body mode again between steps 2 and 3: its next claim
stamps the namespace 5/5/5 again.

Starting a 3.8 server in pointer mode also relaxes a namespace, but only when
the server claims it: a single-tenant server claims its namespace at start,
while a `--multi-tenant` server claims a namespace only when a request opens
it, and only after the first reads were served, so a stop can come before the
claim finished. `GET /<ns>/v0/health` reports the `namespace_storage_format`
of the manifest the server serves, not of a body above the pointer that a
stopped body-mode server left, and `/v0/version` on a multi-tenant server has
no namespace at all. Use `--prepare-rollback` (its exit code is the check) on
single-tenant and multi-tenant stores alike.

## Metrics

| series | meaning |
|---|---|
| `namidb_commit_ack_mode{mode="pointer"\|"body"}` | 1 on the active mode |
| `namidb_commit_body_acks_total` | commits acknowledged after the WAL segment and body alone |
| `namidb_commit_owed_pointers_total{outcome="published"}` | owed pointers this process created |
| `namidb_commit_owed_pointers_total{outcome="published_by_peer"}` | owed pointers found already created with the same bytes (a lost answer or a peer's repair) |
| `namidb_commit_owed_pointers_total{outcome="failed"}` | owed pointers given up on; the session was poisoned and the next claim publishes them |
| `namidb_commit_owed_pointer_retries_total` | owed pointer attempts after the first |
| `namidb_commit_owed_pointer_waits_total`, `namidb_commit_owed_pointer_wait_seconds_total` | commits, flushes and claims that found a pointer still owed, and how long they waited. In steady state a commit waits for it alongside its own PUTs, so the wait overlaps round 1. |

In body mode, `namidb_commit_io_seconds{part="pointer_cas"}` keeps measuring
the pointer creates, which now happen off the acknowledgement path.
`namidb_write_phase_seconds{phase="commit_wait"}` shows what the client
actually waited for.

## Measured

The engine ran on 16 cores of a test machine. Its store was a local rustfs
behind a 30 ms netem delay on every response, so each store request took
about 50 to 60 ms. Group commit used a 5 ms window, as in the three-node load test.
Each run is a 30 s closed loop with the `lg` load generator, on 3.8 lane W
before W10 and on W10 in each mode. The CHANGELOG entry for 3.8.0 has the
figures; the raw outputs are kept with the 3.8 work notes.

## Tests

`crates/namidb-storage/tests/w10_one_round_trip_commit.rs` covers:

- acknowledgement before the pointer lands;
- back-to-back commits keep a contiguous pointer family;
- a writer killed before its pointer lands loses nothing;
- a chain of two unpublished bodies is published by the claim;
- a lost pointer answer is retried into success;
- a pointer that never lands poisons the session and the claim publishes it;
- a zombie writer's acknowledged commit survives the claim;
- the janitor keeps the WAL segment of an unpublished commit;
- format 5 refuses older readers until a pointer-mode claim relaxes it;
- (`crates/namidb-server/tests/x_compat_prepare_rollback.rs`) on a
  multi-tenant store, `--prepare-rollback` relaxes every body-mode namespace,
  including those no request opened and one whose body-mode claim died
  before its pointer landed (pointer at 2/2/2, a 5/5/5 body above it), and
  leaves the others as they were;
- a crash matrix: the writer dies at every object-store mutation of a run of
  commits, with the write landed or lost, and is reopened in either mode.
  Every acknowledged row is recovered, no row appears that was never written,
  and the pointer family stays contiguous.

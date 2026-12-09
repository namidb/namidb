//! 3.7 tail seek, attacked: the highest WAL segment a claim finds with
//! one-page probes must be the one a full listing finds, on every shape of
//! log and every listing behaviour an object store may show, and a writer
//! killed at any step between its WAL append, the acknowledgement, a flush
//! and the manifest commit must reopen with every acknowledged row, no
//! unacknowledged one, and its next segment directly above the highest one
//! a full listing sees.
//!
//! Run once with the defaults (tail seek) and once with
//! `NAMIDB_WAL_TAIL_SEEK=off` (the 3.6 claim): the same invariants hold for
//! both, so the two routes recover the same state from the same bucket.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value;
use namidb_storage::ingest::{OpenBootstrap, WalListRoute};
use namidb_storage::wal::{WalRecord, WalSegment, WalStore};
use namidb_storage::{NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// How a store answers a listing that starts after an offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Listing {
    /// Strictly after the offset, in key order (S3 `start-after`).
    Native,
    /// From the start, whatever the offset.
    IgnoreOffset,
    /// At or after the offset (inclusive).
    Inclusive,
    /// Strictly after the offset, in no particular order (a directory walk
    /// that filters).
    Unordered,
}

const LISTINGS: [Listing; 4] = [
    Listing::Native,
    Listing::IgnoreOffset,
    Listing::Inclusive,
    Listing::Unordered,
];

/// A store that can die at its `crash_at`-th mutation (before or after the
/// mutation lands), and lists the way `listing` says.
#[derive(Debug)]
struct CrashStore {
    inner: Arc<InMemory>,
    listing: Listing,
    mutations: AtomicUsize,
    crash_at: AtomicUsize,
    land_then_fail: bool,
    crashed: AtomicBool,
}

impl fmt::Display for CrashStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CrashStore")
    }
}

fn dead() -> object_store::Error {
    object_store::Error::Generic {
        store: "crash",
        source: "the process died".into(),
    }
}

impl CrashStore {
    fn new(inner: Arc<InMemory>, listing: Listing) -> Arc<Self> {
        Arc::new(Self {
            inner,
            listing,
            mutations: AtomicUsize::new(0),
            crash_at: AtomicUsize::new(usize::MAX),
            land_then_fail: false,
            crashed: AtomicBool::new(false),
        })
    }

    fn crashing(inner: Arc<InMemory>, listing: Listing, at: usize, land: bool) -> Arc<Self> {
        Arc::new(Self {
            inner,
            listing,
            mutations: AtomicUsize::new(0),
            crash_at: AtomicUsize::new(at),
            land_then_fail: land,
            crashed: AtomicBool::new(false),
        })
    }

    fn alive(&self) -> object_store::Result<()> {
        if self.crashed.load(Ordering::SeqCst) {
            Err(dead())
        } else {
            Ok(())
        }
    }

    /// `Ok(true)`: perform the mutation and fail afterwards.
    fn mutation(&self) -> object_store::Result<bool> {
        self.alive()?;
        let n = self.mutations.fetch_add(1, Ordering::SeqCst);
        if n == self.crash_at.load(Ordering::SeqCst) {
            self.crashed.store(true, Ordering::SeqCst);
            if self.land_then_fail {
                return Ok(true);
            }
            return Err(dead());
        }
        Ok(false)
    }

    fn shuffled(
        stream: BoxStream<'static, object_store::Result<ObjectMeta>>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        futures::stream::once(async move {
            let mut all: Vec<ObjectMeta> = stream.try_collect().await?;
            // A fixed scramble: reversed halves, interleaved.
            let half = all.len() / 2;
            let (a, b) = all.split_at_mut(half);
            a.reverse();
            b.reverse();
            let mut out = Vec::with_capacity(half * 2 + 1);
            let mut ai = a.iter().cloned();
            let mut bi = b.iter().cloned();
            loop {
                match (bi.next(), ai.next()) {
                    (None, None) => break,
                    (x, y) => out.extend(x.into_iter().chain(y)),
                }
            }
            Ok::<_, object_store::Error>(futures::stream::iter(out.into_iter().map(Ok)))
        })
        .try_flatten()
        .boxed()
    }

    fn guarded(
        &self,
        stream: BoxStream<'static, object_store::Result<ObjectMeta>>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if self.crashed.load(Ordering::SeqCst) {
            return futures::stream::once(async { Err(dead()) }).boxed();
        }
        stream
    }
}

#[async_trait::async_trait]
impl ObjectStore for CrashStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let fail_after = self.mutation()?;
        let result = self.inner.put_opts(location, payload, opts).await;
        if fail_after {
            return Err(dead());
        }
        result
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        if self.mutation()? {
            return Err(dead());
        }
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.alive()?;
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        if self.crashed.load(Ordering::SeqCst) {
            return futures::stream::once(async { Err(dead()) }).boxed();
        }
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let stream = self.inner.list(prefix);
        let stream = if self.listing == Listing::Unordered {
            Self::shuffled(stream)
        } else {
            stream
        };
        self.guarded(stream)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let stream = match self.listing {
            Listing::Native => self.inner.list_with_offset(prefix, offset),
            Listing::IgnoreOffset => self.inner.list(prefix),
            Listing::Inclusive => {
                let offset = offset.clone();
                self.inner
                    .list(prefix)
                    .try_filter(move |meta| futures::future::ready(meta.location >= offset))
                    .boxed()
            }
            Listing::Unordered => {
                let offset = offset.clone();
                Self::shuffled(self.inner.list(prefix))
                    .try_filter(move |meta| futures::future::ready(meta.location > offset))
                    .boxed()
            }
        };
        self.guarded(stream)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.alive()?;
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        if self.mutation()? {
            return Err(dead());
        }
        self.inner.copy_opts(from, to, options).await
    }
}

/// splitmix64: a reproducible stream without a dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

fn tenant(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

async fn put_raw(inner: &InMemory, path: &Path) {
    inner
        .put(path, PutPayload::from_static(b"s"))
        .await
        .unwrap();
}

async fn full_max(wal: &WalStore) -> Option<u64> {
    wal.list_segments().await.unwrap().last().map(|r| r.seq)
}

/// Random shapes of a WAL family: the seek answers what the full listing
/// answers on every listing behaviour, with foreign keys interleaved.
#[tokio::test]
async fn the_seek_matches_the_full_listing_on_random_shapes() {
    let mut rng = Rng(0x5eed_0001);
    let bases: [u64; 12] = [
        0,
        1,
        15,
        16,
        255,
        4095,
        4096,
        65_535,
        1 << 20,
        (1 << 32) - 3,
        1 << 44,
        (1 << 60) - 500,
    ];
    let mut cases = 0;
    for iteration in 0..160u64 {
        let listing = LISTINGS[(iteration % 4) as usize];
        let inner = Arc::new(InMemory::new());
        let store = CrashStore::new(Arc::clone(&inner), listing);
        let paths = tenant(&format!("shape-{iteration}"));
        let wal = WalStore::new(store.clone() as Arc<dyn ObjectStore>, paths.clone());
        let base = bases[rng.below(bases.len() as u64) as usize] + rng.below(3);
        let mut seqs = BTreeSet::new();
        match rng.below(5) {
            0 => {
                // Dense run.
                let n = rng.below(4_500);
                seqs.extend(base..base + n);
            }
            1 => {
                // Dense run with holes a sweeper left.
                let n = 500 + rng.below(4_000);
                for seq in base..base + n {
                    if rng.below(10) > 2 {
                        seqs.insert(seq);
                    }
                }
            }
            2 => {
                // Sparse random seqs over a wide range.
                let bits = 8 + rng.below(40);
                let span = 1 + rng.below(1 << bits);
                for _ in 0..rng.below(3_000) {
                    seqs.insert(base + rng.below(span));
                }
            }
            3 => {
                // A dense run and stray orphans far above it.
                let n = 1_000 + rng.below(3_000);
                seqs.extend(base..base + n);
                for _ in 0..1 + rng.below(4) {
                    let bits = 1 + rng.below(30);
                    seqs.insert(base + n + 1 + rng.below(1 << bits));
                }
            }
            _ => {
                // Runs straddling page and 16^k edges.
                for edge in [1_000u64, 4_096, 65_536, 1 << 20] {
                    let from = edge.saturating_sub(rng.below(1_200));
                    seqs.extend(from..edge + rng.below(1_200));
                }
            }
        }
        for seq in &seqs {
            put_raw(&inner, &paths.wal_segment(*seq)).await;
        }
        // Foreign keys under wal/ that sort among the segments (never
        // written by the engine; the seek must not be fooled by them).
        if rng.below(3) == 0 {
            let some: Vec<u64> = seqs.iter().copied().step_by(7).take(1_500).collect();
            for seq in some {
                let name = format!("{seq:016x}.wal.part");
                put_raw(&inner, &paths.wal_dir().child(name.as_str())).await;
            }
            put_raw(&inner, &paths.wal_dir().child("zz-notes.txt")).await;
        }
        let expected = full_max(&wal).await;
        let seek = wal.seek_highest_segment().await.unwrap();
        assert_eq!(
            seek.highest,
            expected,
            "iteration {iteration} listing {listing:?} base {base} n {}",
            seqs.len()
        );
        assert!(seek.rounds <= 24, "rounds {}", seek.rounds);
        cases += 1;
    }
    assert_eq!(cases, 160);
}

/// Segments created above and deleted below while the seek runs: the answer
/// is at least every segment present for the whole seek (a full listing's
/// guarantee) and never a segment that was not there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_seek_under_concurrent_appends_and_sweeps() {
    for (round, listing) in LISTINGS.iter().copied().cycle().take(8).enumerate() {
        let inner = Arc::new(InMemory::new());
        let store = CrashStore::new(Arc::clone(&inner), listing);
        let paths = tenant(&format!("churn-{round}"));
        let wal = WalStore::new(store.clone() as Arc<dyn ObjectStore>, paths.clone());
        let low = 1u64;
        let high = 3_000 + round as u64 * 731;
        for seq in low..=high {
            put_raw(&inner, &paths.wal_segment(seq)).await;
        }
        // The segments the churn never touches: the middle of the family.
        let stable_max = high - 200;
        let churn_inner = Arc::clone(&inner);
        let churn_paths = paths.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let churn_stop = Arc::clone(&stop);
        let created_max = Arc::new(AtomicUsize::new(high as usize));
        let churn_created = Arc::clone(&created_max);
        let churn = tokio::spawn(async move {
            let mut rng = Rng(round as u64 + 77);
            let mut next_low = low;
            let mut next_high = high + 1;
            while !churn_stop.load(Ordering::SeqCst) {
                // The sweeper takes the oldest; the tail above the stable
                // part comes and goes (orphans reclaimed, a fenced writer's
                // appends).
                for _ in 0..50 {
                    if next_low >= high / 2 {
                        break;
                    }
                    churn_inner
                        .delete(&churn_paths.wal_segment(next_low))
                        .await
                        .unwrap();
                    next_low += 1;
                }
                // Bounded, so a slow seek on a loaded machine does not feed
                // a family that grows without end.
                if rng.below(2) == 0 && next_high < high + 20_000 {
                    put_raw(&churn_inner, &churn_paths.wal_segment(next_high)).await;
                    churn_created.fetch_max(next_high as usize, Ordering::SeqCst);
                    next_high += 1 + rng.below(3);
                } else {
                    let victim = stable_max + 1 + rng.below(next_high - stable_max - 1);
                    let _ = churn_inner.delete(&churn_paths.wal_segment(victim)).await;
                }
                tokio::task::yield_now().await;
            }
        });
        for _ in 0..5 {
            let started = std::time::Instant::now();
            let seek = wal.seek_highest_segment().await.unwrap();
            eprintln!(
                "churn round {round} {listing:?}: {seek:?} in {:?}",
                started.elapsed()
            );
            let highest = seek.highest.expect("the stable part is always there");
            assert!(
                highest >= stable_max,
                "round {round} {listing:?}: {highest} below a segment present throughout"
            );
            assert!(
                highest <= created_max.load(Ordering::SeqCst) as u64,
                "round {round}: {highest} was never written"
            );
        }
        stop.store(true, Ordering::SeqCst);
        churn.await.unwrap();
    }
}

fn doc(key: &str) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([("key".to_string(), Value::Str(key.to_string()))]),
        schema_version: 1,
        ..Default::default()
    }
}

async fn keys(writer: &WriterSession) -> BTreeSet<String> {
    writer
        .snapshot()
        .scan_label("Doc")
        .await
        .unwrap()
        .into_iter()
        .map(|view| match view.properties.get("key") {
            Some(Value::Str(key)) => key.clone(),
            other => panic!("unexpected key {other:?}"),
        })
        .collect()
}

async fn wal_seqs(inner: &InMemory, paths: &NamespacePaths) -> BTreeSet<u64> {
    inner
        .list(Some(&paths.wal_dir()))
        .filter_map(|meta| async move {
            let meta = meta.ok()?;
            let stem = meta.location.filename()?.strip_suffix(".wal")?.to_string();
            u64::from_str_radix(&stem, 16).ok()
        })
        .collect()
        .await
}

async fn open(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    prepared: bool,
) -> WriterSession {
    try_open(store, paths, prepared).await.unwrap()
}

async fn try_open(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    prepared: bool,
) -> namidb_storage::Result<WriterSession> {
    if prepared {
        let mut writer = WriterSession::open_prepared(
            store,
            paths.clone(),
            SessionCaches::none(),
            namidb_storage::format::FormatUpgrade::Allow,
            OpenBootstrap::Never,
        )
        .await?
        .expect("the namespace exists");
        writer.complete_claim().await?;
        Ok(writer)
    } else {
        WriterSession::open_with_caches(store, paths.clone(), SessionCaches::none()).await
    }
}

/// A flushed namespace over a retained family of `retain` segments, whose
/// last versions are idle claims: its manifest and recent history reference
/// no segment, so a claim seeks.
async fn idle_namespace(inner: &Arc<InMemory>, paths: &NamespacePaths, retain: u64) {
    let mut seg = WalSegment::new(0);
    seg.push(WalRecord {
        lsn: 1,
        payload: bytes::Bytes::from_static(b"retained"),
    });
    let body = seg.encode();
    for seq in 1..=retain {
        inner
            .put(&paths.wal_segment(seq), PutPayload::from(body.clone()))
            .await
            .unwrap();
    }
    let store = CrashStore::new(Arc::clone(inner), Listing::Native);
    let mut writer = open(store.clone(), paths, false).await;
    for key in ["base0", "base1"] {
        writer.upsert_node("Doc", NodeId::new(), &doc(key)).unwrap();
        writer.commit_batch().await.unwrap();
    }
    writer.flush(Schema::empty()).await.unwrap();
    drop(writer);
    for _ in 0..7 {
        drop(open(store.clone(), paths, false).await);
    }
}

#[derive(Default)]
struct Outcome {
    attempted: BTreeSet<String>,
    acked: BTreeSet<String>,
}

/// Open, commit twelve rows one batch each with two flushes in between;
/// stop at the first error (the process dies there).
async fn workload(store: Arc<dyn ObjectStore>, paths: &NamespacePaths, prepared: bool) -> Outcome {
    let mut out = Outcome::default();
    out.acked.extend(["base0".to_string(), "base1".to_string()]);
    let Ok(mut writer) = try_open(store, paths, prepared).await else {
        return out;
    };
    for i in 0..12 {
        let key = format!("r{i}");
        out.attempted.insert(key.clone());
        if writer
            .upsert_node("Doc", NodeId::new(), &doc(&key))
            .is_err()
        {
            return out;
        }
        match writer.commit_batch().await {
            Ok(_) => {
                out.acked.insert(key);
            }
            Err(_) => return out,
        }
        if (i == 4 || i == 9) && writer.flush(Schema::empty()).await.is_err() {
            return out;
        }
    }
    out
}

fn route_is_bounded(route: WalListRoute) -> bool {
    matches!(route, WalListRoute::Floor | WalListRoute::Seek)
}

fn seek_is_off() -> bool {
    std::env::var("NAMIDB_WAL_TAIL_SEEK").is_ok_and(|raw| raw.trim() == "off")
}

/// Kill the writer at every mutation of the workload (its claim, each WAL
/// append, each manifest body and pointer, each flush's SSTs and commit),
/// with the mutation lost or landed, on every listing behaviour; reopen and
/// require every acknowledged row, no unattempted row, and the next segment
/// directly above the highest one a full listing sees.
#[tokio::test]
async fn a_writer_killed_at_any_step_reopens_with_every_acknowledged_row() {
    // How many mutations the workload makes.
    let total = {
        let inner = Arc::new(InMemory::new());
        let paths = tenant("crash-count");
        idle_namespace(&inner, &paths, 1_200).await;
        let store = CrashStore::new(Arc::clone(&inner), Listing::Native);
        let out = workload(store.clone(), &paths, true).await;
        assert_eq!(out.acked.len(), 14);
        store.mutations.load(Ordering::SeqCst)
    };
    assert!(total > 30, "the workload made {total} mutations");
    let mut routes: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut digest = Vec::new();
    let mut runs = 0usize;
    for at in 0..=total {
        for land in [false, true] {
            let listing = LISTINGS[(at + usize::from(land)) % 4];
            let prepared = at % 2 == 0;
            let inner = Arc::new(InMemory::new());
            let paths = tenant(&format!("crash-{at}-{land}"));
            idle_namespace(&inner, &paths, 1_200).await;
            let crashing = CrashStore::crashing(Arc::clone(&inner), listing, at, land);
            let out = workload(crashing.clone(), &paths, prepared).await;
            drop(crashing);

            // The bucket after the death, as the next process finds it.
            let store = CrashStore::new(Arc::clone(&inner), listing);
            let wal = WalStore::new(store.clone() as Arc<dyn ObjectStore>, paths.clone());
            let listed_max = full_max(&wal).await;
            let seek = wal.seek_highest_segment().await.unwrap();
            assert_eq!(
                seek.highest, listed_max,
                "at {at} land {land} {listing:?}: seek and full listing disagree"
            );
            let before = wal_seqs(&inner, &paths).await;

            let mut writer = open(store.clone(), &paths, !prepared).await;
            let route = writer.open_report().wal_list_route;
            *routes.entry(route.as_str()).or_default() += 1;
            if !seek_is_off() && listing != Listing::IgnoreOffset {
                assert!(
                    route_is_bounded(route),
                    "at {at} {listing:?}: route {}",
                    route.as_str()
                );
            }
            let recovered = keys(&writer).await;
            for key in &out.acked {
                assert!(
                    recovered.contains(key),
                    "at {at} land {land} {listing:?}: acknowledged {key} lost; recovered {recovered:?}"
                );
            }
            for key in &recovered {
                assert!(
                    key.starts_with("base") || out.attempted.contains(key),
                    "at {at}: {key} was never written"
                );
            }

            // The next commit lands directly above every visible segment.
            writer
                .upsert_node("Doc", NodeId::new(), &doc("post"))
                .unwrap();
            writer.commit_batch().await.unwrap();
            drop(writer);
            let after = wal_seqs(&inner, &paths).await;
            let fresh: Vec<u64> = after.difference(&before).copied().collect();
            assert_eq!(
                fresh,
                vec![listed_max.unwrap_or(0) + 1],
                "at {at} land {land} {listing:?}: next segment"
            );

            // And everything is there on the next open.
            let writer = open(store.clone(), &paths, prepared).await;
            let mut expected = recovered.clone();
            expected.insert("post".to_string());
            assert_eq!(keys(&writer).await, expected, "at {at} land {land}");
            drop(writer);
            // Everything the route must not change, for a byte comparison
            // of a run with the seek against one with it off.
            digest.push(format!(
                "{at} {land} {listing:?} acked={:?} recovered={:?} next={} wal={:?}",
                out.acked,
                recovered,
                fresh[0],
                after.iter().rev().take(4).collect::<Vec<_>>()
            ));
            runs += 1;
        }
    }
    if let Ok(path) = std::env::var("WAL_TAIL_CRASH_DIGEST") {
        std::fs::write(path, digest.join("\n")).unwrap();
    }
    eprintln!("crash runs {runs} over {total} mutations, reopen routes {routes:?}");
    if !seek_is_off() {
        assert!(routes.get("seek").copied().unwrap_or(0) > 0, "{routes:?}");
        assert!(routes.get("floor").copied().unwrap_or(0) > 0, "{routes:?}");
    }
}

/// The retention sweeper deletes unreferenced segments (oldest first, and
/// the trailing orphans) while a crashed namespace reopens: no acknowledged
/// row is lost and the next commit lands above every segment that stayed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_reopen_beside_a_sweep_keeps_every_acknowledged_row() {
    for at in (0..120).step_by(7) {
        let inner = Arc::new(InMemory::new());
        let paths = tenant(&format!("sweep-{at}"));
        idle_namespace(&inner, &paths, 3_000).await;
        // A crashed writer leaves trailing orphans above the tail too.
        let crashing = CrashStore::crashing(Arc::clone(&inner), Listing::Native, at, true);
        let out = workload(crashing.clone(), &paths, true).await;
        drop(crashing);
        let top = *wal_seqs(&inner, &paths).await.last().unwrap();
        for orphan in [top + 1, top + 5] {
            put_raw(&inner, &paths.wal_segment(orphan)).await;
        }
        let store = CrashStore::new(Arc::clone(&inner), Listing::Native);
        let current = namidb_storage::manifest::ManifestStore::new(
            store.clone() as Arc<dyn ObjectStore>,
            paths.clone(),
        )
        .load_current()
        .await
        .unwrap();
        let referenced: BTreeSet<u64> = current
            .manifest
            .wal_segments
            .iter()
            .map(|segment| segment.seq)
            .collect();
        let sweep_inner = Arc::clone(&inner);
        let sweep_paths = paths.clone();
        let victims: Vec<u64> = (1..=2_000u64).chain([top + 5]).collect();
        let swept_referenced = referenced.clone();
        let sweep = tokio::spawn(async move {
            for (i, seq) in victims.into_iter().enumerate() {
                if swept_referenced.contains(&seq) {
                    continue;
                }
                sweep_inner
                    .delete(&sweep_paths.wal_segment(seq))
                    .await
                    .unwrap();
                if i % 200 == 0 {
                    tokio::task::yield_now().await;
                }
            }
        });
        let mut writer = open(store.clone(), &paths, at % 2 == 0).await;
        sweep.await.unwrap();
        let recovered = keys(&writer).await;
        assert!(
            out.acked.is_subset(&recovered),
            "at {at}: lost {:?}",
            out.acked.difference(&recovered).collect::<Vec<_>>()
        );
        let before = wal_seqs(&inner, &paths).await;
        writer
            .upsert_node("Doc", NodeId::new(), &doc("post"))
            .unwrap();
        writer.commit_batch().await.unwrap();
        drop(writer);
        let after = wal_seqs(&inner, &paths).await;
        let fresh: Vec<u64> = after.difference(&before).copied().collect();
        assert_eq!(fresh.len(), 1);
        assert!(
            fresh[0] > top + 1,
            "at {at}: next {} not above the orphan that stayed",
            fresh[0]
        );
        let writer = open(store.clone(), &paths, true).await;
        let mut expected = recovered;
        expected.insert("post".to_string());
        assert_eq!(keys(&writer).await, expected);
    }
}

/// Two processes wake the same idle namespace at once and race for the
/// claim, then both keep writing, each reopening (and so claiming again,
/// fencing the other) when its session is fenced or poisoned, as a host
/// does: whatever either acknowledged survives, nothing it did not write
/// appears, and the run makes progress.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_writers_racing_for_the_claim_lose_no_acknowledged_write() {
    for round in 0..12 {
        let inner = Arc::new(InMemory::new());
        let paths = tenant(&format!("race-{round}"));
        idle_namespace(&inner, &paths, 2_000).await;
        let listing = LISTINGS[round % 4];
        let store_a: Arc<dyn ObjectStore> = CrashStore::new(Arc::clone(&inner), listing);
        let store_b: Arc<dyn ObjectStore> = CrashStore::new(Arc::clone(&inner), listing);
        let stores = [store_a, store_b];
        let (a, b) = tokio::join!(
            try_open(Arc::clone(&stores[0]), &paths, round % 2 == 0),
            try_open(Arc::clone(&stores[1]), &paths, round % 3 == 0),
        );
        let mut acked = BTreeSet::from(["base0".to_string(), "base1".to_string()]);
        let mut attempted = acked.clone();
        let mut writers: [Option<WriterSession>; 2] = [a.ok(), b.ok()];
        let mut errors = 0usize;
        let mut reopens = 0usize;
        for i in 0..10 {
            for (w, name) in ['a', 'b'].into_iter().enumerate() {
                if writers[w].is_none() {
                    // A host reopens a namespace whose session it dropped.
                    if let Ok(writer) = try_open(Arc::clone(&stores[w]), &paths, i % 2 == 0).await {
                        writers[w] = Some(writer);
                        reopens += 1;
                    }
                }
                let Some(writer) = writers[w].as_mut() else {
                    continue;
                };
                let key = format!("{name}{i}");
                attempted.insert(key.clone());
                if writer
                    .upsert_node("Doc", NodeId::new(), &doc(&key))
                    .is_err()
                {
                    writers[w] = None;
                    continue;
                }
                match writer.commit_batch().await {
                    Ok(_) => {
                        acked.insert(key);
                    }
                    Err(_) => {
                        errors += 1;
                        writers[w] = None;
                    }
                }
            }
        }
        drop(writers);
        let store = CrashStore::new(Arc::clone(&inner), Listing::Native);
        let writer = open(store, &paths, true).await;
        let recovered = keys(&writer).await;
        assert!(
            acked.is_subset(&recovered),
            "round {round}: lost {:?}",
            acked.difference(&recovered).collect::<Vec<_>>()
        );
        assert!(
            recovered.is_subset(&attempted),
            "round {round}: {:?} never written",
            recovered.difference(&attempted).collect::<Vec<_>>()
        );
        assert!(
            acked.len() > 4,
            "round {round}: no progress, acked {acked:?}"
        );
        eprintln!(
            "race round {round}: acked {} recovered {} errors {errors} reopens {reopens}",
            acked.len(),
            recovered.len()
        );
    }
}

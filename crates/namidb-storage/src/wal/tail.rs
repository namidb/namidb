//! 3.7: the highest WAL segment, found without listing the retained log.
//!
//! A writer claim picks its next segment seq strictly above every segment
//! still visible (orphans included: `PutMode::Create` refuses an occupied
//! slot). When the claimed manifest references a segment, the claim lists
//! from there ([`WalStore::list_segments_after`]). When it references none (the
//! namespace is flushed, the usual state of one that was idle), there was no
//! lower bound and the claim listed the whole `wal/` family, which the
//! restore point window keeps for days: one LIST page per thousand segments,
//! over ten seconds on a namespace with a few hundred thousand of them,
//! although nothing needed replay.
//!
//! Segment keys are `wal/<16 lowercase hex digits>.wal` (every release has
//! written them through [`NamespacePaths::wal_segment`], a retried create
//! included), so key order is seq order and "is there a segment above `p`"
//! is one LIST that starts after `wal/<p>.wal` (`start-after`, which
//! object_store sends to S3 and GCS) and reads at most one page. That predicate is monotone in
//! `p`, so the highest segment is found by narrowing an interval with a few
//! such probes at a time: a probe that reaches the end of the listing within
//! its page has seen every key above its offset and gives the answer. The
//! number of rounds grows with the logarithm of the seq, not with the number
//! of segments: four or five rounds of at most 16 concurrent one-page LISTs
//! for any realistic log.
//!
//! The answer is the one a full listing gives (the highest key present), so
//! the next seq does not change. A store that ignores the offset (it pages
//! from the start) is detected, a probe that cannot converge is bounded, and
//! both fall back to the full listing. Stores whose `list_with_offset` lists
//! from the start and filters (object_store's Azure, local file and HTTP
//! stores, and S3 Express directory buckets) keep the full listing: every
//! probe would cost one.
//!
//! `NAMIDB_WAL_TAIL_SEEK`: `auto` (default: every store but those), `on`,
//! `off` (the claim reads up to `NAMIDB_CLAIM_WAL_FLOOR_HISTORY` older
//! manifest versions for a floor and otherwise lists the whole family, as
//! 3.6 did).

use std::sync::OnceLock;

use futures::TryStreamExt;
use object_store::path::Path;
use object_store::ObjectStore;

use super::WalStore;
use crate::error::Result;

/// Keys one probe reads at most: one page of an S3 (or GCS) listing, so a
/// probe is one request.
pub(crate) const TAIL_PROBE_KEYS: usize = 1000;
/// Probes per narrowing round.
const TAIL_SEEK_FANOUT: u64 = 16;
/// Rounds after which the seek gives up and lists the family. A 64-bit seq
/// space narrows below one page in 14 rounds.
const TAIL_SEEK_MAX_ROUNDS: u32 = 24;

/// What [`WalStore::seek_highest_segment`] found and what it cost.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TailSeek {
    /// The highest segment seq present, `None` for an empty family.
    pub highest: Option<u64>,
    /// LIST probes issued (each reads at most one page).
    pub probes: u32,
    /// Rounds of concurrent probes.
    pub rounds: u32,
    /// The seek could not conclude and the family was listed instead.
    pub fell_back: bool,
}

/// `NAMIDB_WAL_TAIL_SEEK`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailSeekMode {
    /// Seek on every store whose offset listing is native.
    Auto,
    /// Seek on every store.
    On,
    /// Never seek (3.6 behaviour).
    Off,
}

/// The process's `NAMIDB_WAL_TAIL_SEEK` (read once).
pub fn tail_seek_mode() -> TailSeekMode {
    static MODE: OnceLock<TailSeekMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("NAMIDB_WAL_TAIL_SEEK")
            .map(|raw| raw.trim().to_ascii_lowercase())
            .as_deref()
        {
            Ok("0" | "off" | "false" | "no") => TailSeekMode::Off,
            Ok("1" | "on" | "true" | "yes" | "always") => TailSeekMode::On,
            _ => TailSeekMode::Auto,
        }
    })
}

/// Whether `store` answers `list_with_offset` from the offset instead of
/// listing from the start and filtering (object_store's default, which its
/// Azure, local file and HTTP stores keep, and which its S3 store uses for
/// S3 Express directory buckets, whose names end in `--x-s3`, because they
/// take no `start-after`). Judged by the store's `Display`, which this
/// crate's store wrappers either pass through or print around the store they
/// wrap (`ReplicaStore(LocalFileSystem(..))`), so the name is looked for
/// anywhere in it. A wrong guess costs time only: a filtering store still
/// answers every probe correctly, one full listing each.
pub fn offset_listing_is_native(store: &dyn ObjectStore) -> bool {
    let name = store.to_string();
    const FILTERING: [&str; 5] = [
        "MicrosoftAzure",
        "LocalFileSystem",
        "LocalFileObjectStore",
        "HttpStore",
        "--x-s3",
    ];
    !FILTERING.iter().any(|filtering| name.contains(filtering))
}

/// One probe: the segments above `after` within one page.
#[derive(Debug, Clone, Copy)]
struct Probe {
    /// The probe's offset (`None`: from the start of the family).
    after: Option<u64>,
    /// The highest segment seq above `after` the page held.
    highest: Option<u64>,
    /// The listing ended within the page: every key above `after` was seen.
    complete: bool,
}

/// The seq of a WAL segment key, `None` for anything else under `wal/`
/// (only fixed-width names sort in seq order, and they are the only ones
/// the engine writes).
fn segment_seq(location: &Path) -> Option<u64> {
    let stem = location.filename()?.strip_suffix(".wal")?;
    if stem.len() != 16 {
        return None;
    }
    u64::from_str_radix(stem, 16).ok()
}

impl WalStore {
    /// Whether a claim on this store finds the next seq with
    /// [`Self::seek_highest_segment`] (see [`tail_seek_mode`]).
    pub fn tail_seek_applies(&self) -> bool {
        match tail_seek_mode() {
            TailSeekMode::On => true,
            TailSeekMode::Off => false,
            TailSeekMode::Auto => offset_listing_is_native(self.store.as_ref()),
        }
    }

    /// The highest WAL segment seq present, the answer a full listing of the
    /// family gives, in a few rounds of one-page LIST probes (see the
    /// module docs). Falls back to the full listing when the store ignores
    /// the offset or the probes do not converge.
    pub async fn seek_highest_segment(&self) -> Result<TailSeek> {
        let mut report = TailSeek::default();
        // A segment seen: the highest is at least `lo`.
        let mut lo: Option<u64> = None;
        // No segment above `hi` (`None`: no bound yet).
        let mut hi: Option<u64> = None;
        // First round: the start of the family (the whole answer for a
        // short log) and every fourth power of two, which brackets the
        // highest seq within a factor of 16.
        let mut points: Vec<Option<u64>> = std::iter::once(None)
            .chain((2..=15).map(|k| Some(1u64 << (4 * k))))
            .collect();
        loop {
            if report.rounds == TAIL_SEEK_MAX_ROUNDS {
                return self
                    .tail_by_listing(report, "the probes did not converge")
                    .await;
            }
            report.rounds += 1;
            report.probes += points.len() as u32;
            let probes =
                futures::future::try_join_all(points.iter().map(|after| self.probe(*after)))
                    .await?;
            let mut exact: Option<u64> = None;
            let mut start_empty = false;
            for probe in probes {
                match (probe.complete, probe.highest, probe.after) {
                    (true, Some(highest), _) => exact = exact.max(Some(highest)),
                    (true, None, Some(after)) => hi = Some(hi.map_or(after, |hi| hi.min(after))),
                    (true, None, None) => start_empty = true,
                    (false, Some(highest), _) => lo = lo.max(Some(highest)),
                    (false, None, _) => {
                        // A full page and nothing above the offset: the
                        // store paged from the start.
                        return self
                            .tail_by_listing(report, "the store ignores the listing offset")
                            .await;
                    }
                }
            }
            if let Some(exact) = exact {
                // A concurrent commit may have landed above it meanwhile;
                // never answer below a segment some probe saw.
                report.highest = Some(exact.max(lo.unwrap_or(0)));
                return Ok(report);
            }
            let Some(low) = lo else {
                if start_empty {
                    return Ok(report);
                }
                return self.tail_by_listing(report, "no probe saw a segment").await;
            };
            let top = hi.unwrap_or(u64::MAX);
            if top <= low {
                if top == low {
                    // `low` exists and nothing is above it.
                    report.highest = Some(low);
                    return Ok(report);
                }
                // Probes disagree (the family changed under them).
                return self.tail_by_listing(report, "the probes disagree").await;
            }
            points = if top - low <= TAIL_PROBE_KEYS as u64 {
                // At most one page above `low`.
                vec![Some(low)]
            } else {
                let span = u128::from(top - low);
                let mut spaced: Vec<Option<u64>> = (1..=TAIL_SEEK_FANOUT)
                    .map(|i| {
                        let offset = span * u128::from(i) / u128::from(TAIL_SEEK_FANOUT + 1);
                        Some(low + offset as u64)
                    })
                    .filter(|p| p.is_some_and(|p| p > low && p < top))
                    .collect();
                spaced.dedup();
                spaced
            };
        }
    }

    /// One page of the family above `after`.
    async fn probe(&self, after: Option<u64>) -> Result<Probe> {
        let wal_dir = self.paths.wal_dir();
        let mut stream = match after {
            Some(seq) => self
                .store
                .list_with_offset(Some(&wal_dir), &self.paths.wal_segment(seq)),
            None => self.store.list(Some(&wal_dir)),
        };
        let mut highest: Option<u64> = None;
        for _ in 0..TAIL_PROBE_KEYS {
            // Never poll past the page: that would request the next one.
            match stream.try_next().await? {
                None => {
                    return Ok(Probe {
                        after,
                        highest,
                        complete: true,
                    })
                }
                Some(meta) => {
                    if let Some(seq) = segment_seq(&meta.location) {
                        // A store that ignores the offset returns keys at or
                        // below it too.
                        if after.is_none_or(|after| seq > after) {
                            highest = highest.max(Some(seq));
                        }
                    }
                }
            }
        }
        Ok(Probe {
            after,
            highest,
            complete: false,
        })
    }

    /// The fallback: list the whole family.
    async fn tail_by_listing(&self, mut report: TailSeek, why: &str) -> Result<TailSeek> {
        tracing::warn!(
            namespace = %self.paths.namespace(),
            reason = why,
            probes = report.probes,
            rounds = report.rounds,
            "WAL tail seek fell back to listing the whole WAL family"
        );
        report.fell_back = true;
        report.highest = self.list_segments().await?.last().map(|r| r.seq);
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use std::fmt;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use futures::stream::BoxStream;
    use futures::StreamExt;
    use namidb_core::NamespaceId;
    use object_store::memory::InMemory;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };

    use super::*;
    use crate::paths::NamespacePaths;

    /// A store that counts listings and the keys they hand out, pages its
    /// listings like S3 (a request per `page` keys), and optionally ignores
    /// the listing offset.
    #[derive(Debug)]
    struct PagedStore {
        inner: Arc<InMemory>,
        page: usize,
        ignore_offset: bool,
        requests: Arc<AtomicUsize>,
        keys: Arc<AtomicUsize>,
    }

    impl fmt::Display for PagedStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "PagedStore")
        }
    }

    impl PagedStore {
        fn paged(
            &self,
            stream: BoxStream<'static, object_store::Result<ObjectMeta>>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            let requests = Arc::clone(&self.requests);
            let keys = Arc::clone(&self.keys);
            let page = self.page;
            let mut served = 0usize;
            stream
                .inspect(move |_| {
                    // The first page was counted when the listing started.
                    if served > 0 && served.is_multiple_of(page) {
                        requests.fetch_add(1, Ordering::SeqCst);
                    }
                    served += 1;
                    keys.fetch_add(1, Ordering::SeqCst);
                })
                .boxed()
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for PagedStore {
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
            self.inner.delete_stream(locations)
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.requests.fetch_add(1, Ordering::SeqCst);
            self.paged(self.inner.list(prefix))
        }
        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.requests.fetch_add(1, Ordering::SeqCst);
            if self.ignore_offset {
                return self.paged(self.inner.list(prefix));
            }
            self.paged(self.inner.list_with_offset(prefix, offset))
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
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

    fn fixture(ignore_offset: bool) -> (Arc<PagedStore>, WalStore) {
        let store = Arc::new(PagedStore {
            inner: Arc::new(InMemory::new()),
            page: TAIL_PROBE_KEYS,
            ignore_offset,
            requests: Arc::new(AtomicUsize::new(0)),
            keys: Arc::new(AtomicUsize::new(0)),
        });
        let paths = NamespacePaths::new("tenants", NamespaceId::new("tail").unwrap());
        let wal = WalStore::new(store.clone() as Arc<dyn ObjectStore>, paths);
        (store, wal)
    }

    async fn put_seqs(store: &PagedStore, wal: &WalStore, seqs: impl IntoIterator<Item = u64>) {
        for seq in seqs {
            store
                .inner
                .put(&wal.paths.wal_segment(seq), PutPayload::from_static(b"s"))
                .await
                .unwrap();
        }
    }

    fn reset(store: &PagedStore) -> (usize, usize) {
        (
            store.requests.swap(0, Ordering::SeqCst),
            store.keys.swap(0, Ordering::SeqCst),
        )
    }

    async fn full_max(wal: &WalStore) -> Option<u64> {
        wal.list_segments().await.unwrap().last().map(|r| r.seq)
    }

    #[tokio::test]
    async fn an_empty_family_has_no_highest_segment() {
        let (_store, wal) = fixture(false);
        let seek = wal.seek_highest_segment().await.unwrap();
        assert_eq!(seek.highest, None);
        assert!(!seek.fell_back);
        assert_eq!(seek.rounds, 1);
    }

    #[tokio::test]
    async fn a_short_family_is_answered_by_its_first_page() {
        let (store, wal) = fixture(false);
        put_seqs(&store, &wal, 1..=40).await;
        let seek = wal.seek_highest_segment().await.unwrap();
        assert_eq!(seek.highest, Some(40));
        assert_eq!(seek.rounds, 1);
        assert!(!seek.fell_back);
    }

    #[tokio::test]
    async fn the_seek_agrees_with_the_full_listing_on_every_shape() {
        // Dense tails, gaps left by the sweeper at the low end, isolated
        // orphans above the tail, one segment, page-sized edges and seqs
        // beyond 2^32.
        let shapes: Vec<Vec<u64>> = vec![
            vec![1],
            vec![7],
            (1..=999).collect(),
            (1..=1000).collect(),
            (1..=1001).collect(),
            (1..=2000).collect(),
            (5000..=12_000).collect(),
            (1..=3000).chain([9000]).collect(),
            (1..=3000).chain([3002, 65_536, 65_537]).collect(),
            (60_000..=62_000).chain([1 << 20]).collect(),
            vec![4096, 4097],
            vec![(1u64 << 33) + 5],
            ((1u64 << 40)..(1u64 << 40) + 1500).collect(),
            vec![u64::MAX - 1],
            (0..50).map(|i| i * 997 + 3).collect(),
        ];
        for seqs in shapes {
            let (store, wal) = fixture(false);
            put_seqs(&store, &wal, seqs.iter().copied()).await;
            let expected = full_max(&wal).await;
            reset(&store);
            let seek = wal.seek_highest_segment().await.unwrap();
            assert_eq!(
                seek.highest,
                expected,
                "shape {:?}..",
                &seqs[..seqs.len().min(3)]
            );
            assert!(!seek.fell_back, "shape {:?}", &seqs[..seqs.len().min(3)]);
            // Seqs grow by one per commit: below 2^32 is any real log, and
            // its tail is found in a handful of rounds.
            let bound = if expected.unwrap_or(0) < 1 << 32 {
                6
            } else {
                16
            };
            assert!(
                seek.rounds <= bound,
                "rounds {} for {expected:?}",
                seek.rounds
            );
        }
    }

    #[tokio::test]
    async fn a_long_family_costs_a_few_rounds_of_single_pages() {
        let (store, wal) = fixture(false);
        let total = 120_000u64;
        // The sweeper reclaimed the oldest 20k.
        put_seqs(&store, &wal, 20_001..=total).await;
        reset(&store);
        let seek = wal.seek_highest_segment().await.unwrap();
        let (requests, keys) = reset(&store);
        assert_eq!(seek.highest, Some(total));
        assert!(!seek.fell_back);
        assert!(seek.rounds <= 5, "rounds {}", seek.rounds);
        // One request per probe: no probe read past its page.
        assert_eq!(requests, seek.probes as usize, "requests {requests}");
        assert!(requests <= 70, "requests {requests}");
        assert!(keys <= requests * TAIL_PROBE_KEYS);
        // A full listing pays a page per thousand keys.
        let _ = full_max(&wal).await;
        let (full_requests, _) = reset(&store);
        assert!(
            full_requests >= 100,
            "full listing requests {full_requests}"
        );
    }

    #[tokio::test]
    async fn a_store_that_ignores_the_offset_falls_back_to_the_full_listing() {
        let (store, wal) = fixture(true);
        put_seqs(&store, &wal, 1..=4500).await;
        let seek = wal.seek_highest_segment().await.unwrap();
        assert_eq!(seek.highest, Some(4500));
        assert!(seek.fell_back);
        // A short family is still answered by the first page.
        let (store, wal) = fixture(true);
        put_seqs(&store, &wal, 1..=30).await;
        let seek = wal.seek_highest_segment().await.unwrap();
        assert_eq!(seek.highest, Some(30));
        assert!(!seek.fell_back);
    }

    #[tokio::test]
    async fn foreign_keys_under_wal_are_ignored() {
        let (store, wal) = fixture(false);
        put_seqs(&store, &wal, 1..=2500).await;
        for name in ["zz-notes.txt", "0000000000000001.tmp", "abc.wal", "~lock"] {
            store
                .inner
                .put(
                    &Path::from(format!("tenants/tail/wal/{name}")),
                    PutPayload::from_static(b"x"),
                )
                .await
                .unwrap();
        }
        let seek = wal.seek_highest_segment().await.unwrap();
        assert_eq!(seek.highest, Some(2500));
        assert!(!seek.fell_back);
    }

    #[tokio::test]
    async fn a_concurrent_sweep_of_old_segments_does_not_change_the_answer() {
        let (store, wal) = fixture(false);
        put_seqs(&store, &wal, 1..=30_000).await;
        let inner = Arc::clone(&store.inner);
        let paths = wal.paths.clone();
        let sweep = tokio::spawn(async move {
            for seq in 1..=20_000u64 {
                inner.delete(&paths.wal_segment(seq)).await.unwrap();
                if seq % 500 == 0 {
                    tokio::task::yield_now().await;
                }
            }
        });
        let seek = wal.seek_highest_segment().await.unwrap();
        sweep.await.unwrap();
        assert_eq!(seek.highest, Some(30_000));
    }

    #[test]
    fn only_fixed_width_hex_names_are_segments() {
        assert_eq!(
            segment_seq(&Path::from("a/wal/000000000000002a.wal")),
            Some(42)
        );
        assert_eq!(segment_seq(&Path::from("a/wal/2a.wal")), None);
        assert_eq!(segment_seq(&Path::from("a/wal/000000000000002a.tmp")), None);
        assert_eq!(segment_seq(&Path::from("a/wal/zzzzzzzzzzzzzzzz.wal")), None);
    }

    #[test]
    fn filtering_stores_keep_the_full_listing() {
        let memory = InMemory::new();
        assert!(offset_listing_is_native(&memory));
        let dir = tempfile::tempdir().unwrap();
        let local = object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap();
        assert!(!offset_listing_is_native(&local));
        let ours = crate::local::LocalFileObjectStore::new(dir.path()).unwrap();
        assert!(!offset_listing_is_native(&ours));
        // A wrapper that prints the store it wraps.
        let wrapped = crate::replica_store::ReplicaStore::wrap(Arc::new(local));
        assert!(!offset_listing_is_native(wrapped.as_ref()));
        // S3 lists from the offset, except a directory bucket (S3 Express).
        let s3 = |bucket: &str| {
            object_store::aws::AmazonS3Builder::new()
                .with_bucket_name(bucket)
                .with_region("us-east-1")
                .with_access_key_id("k")
                .with_secret_access_key("s")
                .build()
                .unwrap()
        };
        assert!(offset_listing_is_native(&s3("general-purpose")));
        assert!(!offset_listing_is_native(&s3("dir--use1-az4--x-s3")));
    }
}

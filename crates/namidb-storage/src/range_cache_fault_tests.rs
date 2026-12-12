//! Fault injection for the on-disk range-cache tier: block files damaged
//! (bit flips, garbage, torn and truncated writes, deletion) underneath a
//! running cache and across a reopen. The object store stays authoritative:
//! every read must return its exact bytes, a damaged entry must be refetched
//! (never served, never an error the caller sees), and a damaged entry must
//! not stay unusable: once refetched it is cached again.

use std::path::{Path, PathBuf};
use std::time::Duration;

use object_store::memory::InMemory;
use object_store::{ObjectStoreExt, PutPayload};

use super::*;

const OBJECTS: usize = 4;
const OBJECT_BYTES: usize = 128 * 1024;
const PAGE: u64 = 16 * 1024;

fn fault_config(path: &Path) -> RangeCacheConfig {
    let mut config = RangeCacheConfig::hybrid(2 * 1024 * 1024, path, 32 * 1024 * 1024);
    config.max_entry_bytes = 64 * 1024;
    config.page_size_bytes = PAGE as usize;
    config.block_size_bytes = 1024 * 1024;
    config.write_buffer_bytes = 256 * 1024;
    config.key_namespace = "test-faults".into();
    config
}

fn disk_tempdir() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix(".range-cache-fault-")
        .tempdir_in(env!("CARGO_MANIFEST_DIR"))
        .unwrap()
}

struct Fixture {
    store: Arc<dyn ObjectStore>,
    bodies: Vec<(ObjectPath, Bytes)>,
}

impl Fixture {
    async fn new() -> Self {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let mut bodies = Vec::new();
        for object in 0..OBJECTS {
            let location = ObjectPath::from(format!("objects/fault-{object}"));
            let body = Bytes::from(
                (0..OBJECT_BYTES)
                    .map(|i| ((i * 31 + object * 7 + i / 4096) % 251) as u8)
                    .collect::<Vec<_>>(),
            );
            store
                .put(&location, PutPayload::from(body.clone()))
                .await
                .unwrap();
            bodies.push((location, body));
        }
        Self { store, bodies }
    }

    /// Read every page of every object through `cache` the way query reads
    /// do (a pinned source that bypasses a local cache failure). Returns the
    /// authoritative GETs the pass issued.
    async fn read_all(&self, cache: &ImmutableRangeCache) -> u64 {
        let mut remote = 0;
        for (location, body) in &self.bodies {
            // One object at a time, letting the device drain in between: a
            // burst larger than the submit queue drops device writes by
            // design, which is not what these tests look at.
            device_wait(cache).await;
            let meta = self.store.head(location).await.unwrap();
            let source = PinnedObjectRangeSource::from_meta_with_cache(
                self.store.clone(),
                meta,
                Some(cache.clone()),
            )
            .unwrap();
            for start in (0..OBJECT_BYTES as u64).step_by(PAGE as usize) {
                // An unaligned sub-range, so reads assemble from cached pages.
                let range = start + 100..start + PAGE - 100;
                let got = source
                    .read_range(range.clone())
                    .await
                    .unwrap_or_else(|error| panic!("read {location} {range:?}: {error}"));
                assert_eq!(
                    got,
                    body.slice(range.start as usize..range.end as usize),
                    "{location} {range:?} returned bytes the store does not hold"
                );
            }
            remote += source.stats().remote_requests;
        }
        remote
    }
}

fn block_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(FOYER_BLOCK_FILE_PREFIX))
        })
        .collect();
    files.sort();
    files
}

/// Block files that hold data (non-zero bytes somewhere).
fn written_block_files(dir: &Path) -> Vec<PathBuf> {
    block_files(dir)
        .into_iter()
        .filter(|path| std::fs::read(path).unwrap().iter().any(|byte| *byte != 0))
        .collect()
}

/// Flip one bit every `stride` bytes of every written block file.
fn flip_bits(dir: &Path, stride: usize) -> usize {
    use std::os::unix::fs::FileExt;
    let mut flipped = 0;
    for path in written_block_files(dir) {
        let mut bytes = std::fs::read(&path).unwrap();
        let mut offset = 1;
        while offset < bytes.len() {
            bytes[offset] ^= 0x10;
            offset += stride;
            flipped += 1;
        }
        // Rewrite in place: the running cache may hold the file open.
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.write_all_at(&bytes, 0).unwrap();
    }
    flipped
}

async fn populated(dir: &Path, fixture: &Fixture) -> ImmutableRangeCache {
    let cache = ImmutableRangeCache::open(fault_config(dir)).await.unwrap();
    let remote = fixture.read_all(&cache).await;
    assert_eq!(remote, (OBJECTS * OBJECT_BYTES) as u64 / PAGE);
    device_wait(&cache).await;
    // Serve the next pass from the device, not RAM.
    cache.clear_memory();
    cache
}

async fn device_wait(cache: &ImmutableRangeCache) {
    if let RangeCacheBackend::Hybrid(hybrid) = &cache.cache {
        hybrid.storage().wait().await;
    }
}

async fn reopened(dir: &Path, cache: ImmutableRangeCache) -> ImmutableRangeCache {
    cache.close().await.unwrap();
    drop(cache);
    ImmutableRangeCache::open(fault_config(dir)).await.unwrap()
}

/// After a fault pass, damaged entries must have been refetched and cached
/// again: a later pass is served without authoritative GETs.
async fn assert_recached(fixture: &Fixture, cache: &ImmutableRangeCache, label: &str) {
    // One pass may still refetch what the damaged pass could not re-admit.
    let _ = fixture.read_all(cache).await;
    // From the device, not RAM: the refetched entries were rewritten there.
    device_wait(cache).await;
    cache.clear_memory();
    let remote = fixture.read_all(cache).await;
    assert_eq!(
        remote, 0,
        "{label}: damaged entries stay uncached ({remote} GETs on a warm pass)"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn device_entries_pass_the_baseline_restart() {
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let cache = populated(dir.path(), &fixture).await;
    assert_eq!(fixture.read_all(&cache).await, 0, "served from the device");
    let cache = reopened(dir.path(), cache).await;
    assert_eq!(
        fixture.read_all(&cache).await,
        0,
        "recovered after a restart"
    );
    assert!(cache.stats().disk_hits > 0);
    cache.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bit_flips_under_a_running_cache_are_refetched() {
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let cache = populated(dir.path(), &fixture).await;
    assert!(flip_bits(dir.path(), 4093) > 0);
    let remote = fixture.read_all(&cache).await;
    assert!(remote > 0, "corrupt entries are refetched, not served");
    assert_recached(&fixture, &cache, "bit flips (running)").await;
    cache.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bit_flips_across_a_restart_are_refetched() {
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let cache = populated(dir.path(), &fixture).await;
    cache.close().await.unwrap();
    drop(cache);
    assert!(flip_bits(dir.path(), 997) > 0);
    let cache = ImmutableRangeCache::open(fault_config(dir.path()))
        .await
        .unwrap();
    fixture.read_all(&cache).await;
    assert_recached(&fixture, &cache, "bit flips (restart)").await;
    cache.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn garbage_block_files_across_a_restart_are_refetched() {
    use rand::RngCore;
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let cache = populated(dir.path(), &fixture).await;
    cache.close().await.unwrap();
    drop(cache);
    let mut rng = rand::thread_rng();
    for path in block_files(dir.path()) {
        let len = std::fs::metadata(&path).unwrap().len() as usize;
        let mut bytes = vec![0u8; len];
        rng.fill_bytes(&mut bytes);
        std::fs::write(&path, bytes).unwrap();
    }
    let cache = ImmutableRangeCache::open(fault_config(dir.path()))
        .await
        .unwrap();
    assert_eq!(
        fixture.read_all(&cache).await,
        (OBJECTS * OBJECT_BYTES) as u64 / PAGE,
        "nothing survives random block contents"
    );
    assert_recached(&fixture, &cache, "garbage (restart)").await;
    cache.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn truncated_block_files_under_a_running_cache_are_refetched() {
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let cache = populated(dir.path(), &fixture).await;
    let written = written_block_files(dir.path());
    assert!(!written.is_empty());
    for path in &written {
        // A torn tail: not page-aligned, inside the written data.
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_len(PAGE_BYTES as u64 * 5 + 123)
            .unwrap();
    }
    let remote = fixture.read_all(&cache).await;
    assert!(remote > 0, "entries past the truncation are refetched");
    assert_recached(&fixture, &cache, "truncation (running)").await;
    cache.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn truncated_and_deleted_block_files_across_a_restart_are_refetched() {
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let cache = populated(dir.path(), &fixture).await;
    cache.close().await.unwrap();
    drop(cache);
    for (i, path) in written_block_files(dir.path()).iter().enumerate() {
        match i % 3 {
            0 => std::fs::remove_file(path).unwrap(),
            1 => std::fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_len(0)
                .unwrap(),
            _ => std::fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_len(PAGE_BYTES as u64 * 3 + 7)
                .unwrap(),
        }
    }
    let cache = ImmutableRangeCache::open(fault_config(dir.path()))
        .await
        .unwrap();
    fixture.read_all(&cache).await;
    assert_recached(&fixture, &cache, "truncation/deletion (restart)").await;
    cache.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn block_files_deleted_under_a_running_cache_keep_serving() {
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let cache = populated(dir.path(), &fixture).await;
    for path in block_files(dir.path()) {
        std::fs::remove_file(path).unwrap();
    }
    // Open descriptors keep the unlinked files readable.
    fixture.read_all(&cache).await;
    assert_recached(&fixture, &cache, "deletion (running)").await;
    let cache = reopened(dir.path(), cache).await;
    fixture.read_all(&cache).await;
    assert_recached(&fixture, &cache, "deletion (restart)").await;
    cache.close().await.unwrap();
}

fn rss_anon_bytes() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|line| line.strip_prefix("RssAnon:"))
        .and_then(|value| {
            value
                .trim()
                .trim_end_matches("kB")
                .trim()
                .parse::<usize>()
                .ok()
        })
        .map_or(0, |kib| kib * 1024)
}

/// Measures the device index's resident memory per entry and the reopen
/// (recovery) time. Not a regression test: run on demand with
/// `RANGE_CACHE_BENCH_DIR`, `RANGE_CACHE_BENCH_ENTRIES` and
/// `RANGE_CACHE_BENCH_ENTRY_BYTES` (4096 or more).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measurement; writes entries x entry bytes to RANGE_CACHE_BENCH_DIR"]
async fn device_index_memory_and_recovery_measurement() {
    let dir = PathBuf::from(std::env::var("RANGE_CACHE_BENCH_DIR").expect("RANGE_CACHE_BENCH_DIR"));
    let entries: usize = std::env::var("RANGE_CACHE_BENCH_ENTRIES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(100_000);
    let entry_bytes: usize = std::env::var("RANGE_CACHE_BENCH_ENTRY_BYTES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4096);
    let block: usize = std::env::var("RANGE_CACHE_BENCH_BLOCK_BYTES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_NVME_CACHE_BLOCK_BYTES);
    // Serialized entries are page-aligned: header + key + value rounded up.
    let on_disk = (entry_bytes + 200).div_ceil(PAGE_BYTES) * PAGE_BYTES;
    let device = (entries * on_disk * 5 / 4).div_ceil(block) * block;
    let mut config =
        RangeCacheConfig::hybrid(device / 4096 * 200 + 256 * 1024 * 1024, &dir, device);
    config.page_size_bytes = 4096.max(entry_bytes.min(DEFAULT_RANGE_CACHE_PAGE_BYTES));
    config.max_entry_bytes = entry_bytes.max(config.page_size_bytes);
    config.block_size_bytes = block;
    config.write_buffer_bytes = 16 * 1024 * 1024;
    config.key_namespace = "bench-index".into();
    if let Ok(value) = std::env::var("RANGE_CACHE_BENCH_RECOVER_CONCURRENCY") {
        config.device.recover_concurrency = value.parse().unwrap();
    }
    let value = Bytes::from(vec![0x5au8; entry_bytes]);
    if std::env::var("RANGE_CACHE_BENCH_REOPEN_ONLY").is_ok() {
        // A fresh process: what recovery alone costs in time and memory.
        let before = rss_anon_bytes();
        let started = std::time::Instant::now();
        let reopened = ImmutableRangeCache::open(config).await.unwrap();
        let recover_secs = started.elapsed().as_secs_f64();
        let recovered = rss_anon_bytes();
        reopened.close().await.unwrap();
        println!(
            "BENCH reopen_only entries={entries} entry_bytes={entry_bytes} block={block} \
             device={device} recover_concurrency={} recover_s={recover_secs:.3} rss_before={before} \
             rss_recovered={recovered} recovered_bytes_per_entry={:.1}",
            reopened.config().device.recover_concurrency,
            recovered.saturating_sub(before) as f64 / entries.max(1) as f64,
        );
        return;
    }

    let before = rss_anon_bytes();
    let cache = ImmutableRangeCache::open(config.clone()).await.unwrap();
    let opened = rss_anon_bytes();
    let started = std::time::Instant::now();
    let mut inserted = 0usize;
    let mut warm = (opened, 0usize);
    let mut pending = 0usize;
    let flush_bytes: usize = std::env::var("RANGE_CACHE_BENCH_FLUSH_BYTES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8 * 1024 * 1024);
    for i in 0..entries {
        let key = ImmutableRangeKey::new(
            format!("bench/object-{}", i / 64),
            "etag-bench",
            (i % 64) as u64 * entry_bytes as u64..(i % 64 + 1) as u64 * entry_bytes as u64,
        )
        .unwrap();
        let storage_key = cache.storage_key(&key);
        if cache.cache.insert_disk_only(storage_key, value.clone()) {
            inserted += 1;
        }
        pending += entry_bytes;
        if pending >= flush_bytes {
            // Keep the submit queue below its threshold; a smaller
            // RANGE_CACHE_BENCH_FLUSH_BYTES writes smaller blobs (more
            // blob indexes for the recovery scan), as a trickle of reads does.
            device_wait(&cache).await;
            pending = 0;
        }
        if i == 20_000 {
            // Buffers and pools are allocated by now; the index grows on.
            warm = (rss_anon_bytes(), inserted);
        }
    }
    device_wait(&cache).await;
    let write_secs = started.elapsed().as_secs_f64();
    cache.clear_memory();
    let filled = rss_anon_bytes();
    cache.close().await.unwrap();
    drop(cache);
    let closed = rss_anon_bytes();

    let started = std::time::Instant::now();
    let reopened = ImmutableRangeCache::open(config).await.unwrap();
    let recover_secs = started.elapsed().as_secs_f64();
    let recovered = rss_anon_bytes();
    let mut found = 0usize;
    for i in (0..entries).step_by((entries / 1000).max(1)) {
        let key = ImmutableRangeKey::new(
            format!("bench/object-{}", i / 64),
            "etag-bench",
            (i % 64) as u64 * entry_bytes as u64..(i % 64 + 1) as u64 * entry_bytes as u64,
        )
        .unwrap();
        if reopened.get_key(&key).await.unwrap().is_some() {
            found += 1;
        }
    }
    reopened.close().await.unwrap();
    println!(
        "BENCH entries={entries} inserted={inserted} entry_bytes={entry_bytes} block={block} \
         device={device} direct_io={} write_s={write_secs:.2} rss_before={before} rss_open={opened} \
         rss_filled={filled} rss_closed={closed} index_bytes_per_entry={:.1} recover_s={recover_secs:.3} \
         rss_recovered={recovered} recovered_bytes_per_entry={:.1} sampled_found={found}",
        reopened.direct_io(),
        filled.saturating_sub(warm.0) as f64 / inserted.saturating_sub(warm.1).max(1) as f64,
        recovered.saturating_sub(closed) as f64 / inserted.max(1) as f64,
    );
}

#[test]
fn large_devices_get_larger_blocks_and_small_ones_keep_theirs() {
    const GIB: usize = 1024 * 1024 * 1024;
    for capacity in [GIB, 8 * GIB, 32 * GIB, 128 * GIB] {
        assert_eq!(
            default_nvme_block_bytes(capacity),
            DEFAULT_NVME_CACHE_BLOCK_BYTES,
            "{capacity}: the 3.6.0 layout"
        );
    }
    assert_eq!(default_nvme_block_bytes(129 * GIB), 32 * 1024 * 1024);
    assert_eq!(default_nvme_block_bytes(4096 * GIB), 512 * 1024 * 1024);
    assert_eq!(default_nvme_block_bytes(1 << 50), 1024 * 1024 * 1024);
    for capacity in [129 * GIB, 1024 * GIB, 4096 * GIB, 8192 * GIB] {
        assert!(
            capacity / default_nvme_block_bytes(capacity) <= DEFAULT_NVME_CACHE_MAX_BLOCK_FILES
        );
    }
    // The production configuration path picks it too.
    let config = RangeCacheConfig::hybrid(GIB, "/unused", 4096 * GIB);
    assert_eq!(config.block_size_bytes, 512 * 1024 * 1024);
}

#[test]
fn block_files_never_take_more_than_half_the_open_file_limit() {
    const GIB: usize = 1024 * 1024 * 1024;
    let mut config = RangeCacheConfig::hybrid(GIB, "/unused", 32 * GIB);
    config.key_namespace = "test-fd".into();
    // 2048 block files of 16 MiB against a soft limit of 1024.
    fit_block_files_to_fd_limit(&mut config, Some(1024)).unwrap();
    assert_eq!(
        config.disk_capacity_bytes,
        512 * DEFAULT_NVME_CACHE_BLOCK_BYTES
    );
    config.validate().unwrap();
    let mut roomy = RangeCacheConfig::hybrid(GIB, "/unused", 32 * GIB);
    fit_block_files_to_fd_limit(&mut roomy, Some(65_536)).unwrap();
    assert_eq!(roomy.disk_capacity_bytes, 32 * GIB);
    fit_block_files_to_fd_limit(&mut roomy, None).unwrap();
    assert_eq!(roomy.disk_capacity_bytes, 32 * GIB);
    let mut starved = RangeCacheConfig::hybrid(GIB, "/unused", 32 * GIB);
    assert!(fit_block_files_to_fd_limit(&mut starved, Some(10)).is_err());
}

#[test]
fn stale_and_foreign_geometry_block_files_are_removed() {
    let dir = disk_tempdir();
    let block = 1024 * 1024;
    let file = |index: usize| {
        dir.path()
            .join(format!("{FOYER_BLOCK_FILE_PREFIX}{index:08}"))
    };
    for index in 0..10 {
        std::fs::write(file(index), vec![1u8; PAGE_BYTES]).unwrap();
    }
    std::fs::write(dir.path().join("unrelated"), b"keep").unwrap();
    // A 3.6.0 directory (no record) keeps the blocks it still uses.
    prepare_block_files(dir.path(), block, 4 * block).unwrap();
    assert!((0..4).all(|index| file(index).exists()));
    assert!(
        (4..10).all(|index| !file(index).exists()),
        "past the device's end"
    );
    assert!(dir.path().join("unrelated").exists());
    // Same geometry: nothing changes.
    prepare_block_files(dir.path(), block, 4 * block).unwrap();
    assert!((0..4).all(|index| file(index).exists()));
    // Another block size: the old layout is dropped.
    prepare_block_files(dir.path(), 2 * block, 8 * block).unwrap();
    assert!((0..10).all(|index| !file(index).exists()));
    assert!(dir.path().join("unrelated").exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_smaller_device_keeps_its_entries_and_frees_the_rest() {
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let cache = populated(dir.path(), &fixture).await;
    cache.close().await.unwrap();
    drop(cache);
    assert_eq!(block_files(dir.path()).len(), 32);
    let mut smaller = fault_config(dir.path());
    smaller.disk_capacity_bytes = 16 * 1024 * 1024;
    let cache = ImmutableRangeCache::open(smaller).await.unwrap();
    assert_eq!(
        block_files(dir.path()).len(),
        16,
        "blocks past the end are removed"
    );
    // Whatever is still on the device is served, the rest is refetched.
    fixture.read_all(&cache).await;
    assert!(
        cache.stats().disk_hits > 0,
        "entries in the kept blocks survive"
    );
    cache.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deferred_open_reads_from_the_store_until_its_device_is_recovered() {
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let cache = populated(dir.path(), &fixture).await;
    cache.close().await.unwrap();
    drop(cache);

    DEFERRED_OPEN_HELD.store(true, Ordering::SeqCst);
    let cache = ImmutableRangeCache::open_deferred(fault_config(dir.path()), |_| {}).unwrap();
    assert!(!cache.is_ready());
    let all = (OBJECTS * OBJECT_BYTES) as u64 / PAGE;
    assert_eq!(
        fixture.read_all(&cache).await,
        all,
        "recovering: every read is remote"
    );
    assert_eq!(
        fixture.read_all(&cache).await,
        all,
        "and nothing is cached meanwhile"
    );
    assert_eq!(cache.memory_usage_bytes(), 0);
    DEFERRED_OPEN_HELD.store(false, Ordering::SeqCst);
    DEFERRED_OPEN_RELEASE.notify_waiters();
    tokio::time::timeout(Duration::from_secs(30), cache.ready())
        .await
        .unwrap();
    assert!(cache.is_ready());
    assert_eq!(cache.direct_io(), cfg!(target_os = "linux"));
    assert_eq!(
        fixture.read_all(&cache).await,
        0,
        "recovered: served from the device"
    );
    assert!(cache.stats().disk_hits > 0);
    cache.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deferred_open_that_fails_serves_from_ram() {
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    // Another holder of the directory: the device cannot open.
    let holder = ImmutableRangeCache::open(fault_config(dir.path()))
        .await
        .unwrap();
    let cache = ImmutableRangeCache::open_deferred(fault_config(dir.path()), |_| {}).unwrap();
    tokio::time::timeout(Duration::from_secs(30), cache.ready())
        .await
        .unwrap();
    assert!(!cache.direct_io());
    // What it reports is what it runs: no device.
    assert!(!cache.is_hybrid());
    assert_eq!(cache.disk_capacity_bytes(), 0);
    assert_eq!(cache.disk_index_estimate_bytes(), 0);
    let all = (OBJECTS * OBJECT_BYTES) as u64 / PAGE;
    assert_eq!(fixture.read_all(&cache).await, all);
    assert!(fixture.read_all(&cache).await < all, "the RAM tier caches");
    holder.close().await.unwrap();
}

#[test]
fn the_smallest_device_entry_is_configurable_and_sizes_the_index() {
    const GIB: usize = 1024 * 1024 * 1024;
    let mut config = RangeCacheConfig::hybrid(GIB, "/unused", 8 * GIB);
    config.key_namespace = "test-min-entry".into();
    assert_eq!(config.disk_min_entry_bytes(), DISK_MIN_ENTRY_BYTES);
    let default_index = config.disk_index_estimate_bytes();
    config.device_min_entry_bytes = 16 * 1024;
    config.validate().unwrap();
    assert_eq!(config.disk_min_entry_bytes(), 16 * 1024);
    assert!(config.disk_index_estimate_bytes() > 3 * default_index);
    config.device_min_entry_bytes = 1000;
    assert!(config.validate().is_err(), "not a multiple of a page");
    // Routing follows it, capped by the page size: with the default 256 KiB
    // pages, the default minimum keeps 16 KiB entries off the device.
    config.device_min_entry_bytes = DISK_MIN_ENTRY_BYTES;
    assert_eq!(config.page_size_bytes, DEFAULT_RANGE_CACHE_PAGE_BYTES);
    assert_eq!(config.disk_min_entry_bytes(), DISK_MIN_ENTRY_BYTES);
    config.device_min_entry_bytes = 16 * 1024;
    assert_eq!(config.disk_min_entry_bytes(), 16 * 1024);
    config.page_size_bytes = 8 * 1024;
    assert_eq!(
        config.disk_min_entry_bytes(),
        8 * 1024,
        "never above a page"
    );
}

fn block_file(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("{FOYER_BLOCK_FILE_PREFIX}{index:08}"))
}

#[test]
fn reserving_the_device_keeps_existing_entries_and_allocates_every_block() {
    use std::os::unix::fs::{FileExt, MetadataExt};
    const BLOCK: usize = 1024 * 1024;
    let dir = disk_tempdir();
    let stamp = b"an entry written before the restart";
    std::fs::write(block_file(dir.path(), 1), stamp).unwrap();
    let capacity = reserve_block_files(dir.path(), BLOCK, 10 * BLOCK, reserve_file_space).unwrap();
    assert_eq!(capacity, 10 * BLOCK);
    for index in 0..10 {
        let meta = std::fs::metadata(block_file(dir.path(), index)).unwrap();
        assert_eq!(meta.len(), BLOCK as u64);
        // Allocated, not sparse (st_blocks counts 512-byte sectors).
        assert!(
            meta.blocks() * 512 >= BLOCK as u64,
            "block {index} is sparse"
        );
    }
    let mut kept = vec![0u8; stamp.len()];
    File::open(block_file(dir.path(), 1))
        .unwrap()
        .read_exact_at(&mut kept, 0)
        .unwrap();
    assert_eq!(&kept, stamp);
    assert!(!block_file(dir.path(), 10).exists());
}

static RESERVE_ROOM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn reserve_with_room(_: &File, _: u64) -> std::io::Result<Reservation> {
    let room = RESERVE_ROOM.load(std::sync::atomic::Ordering::SeqCst);
    if room == 0 {
        return Ok(Reservation::NoSpace);
    }
    RESERVE_ROOM.store(room - 1, std::sync::atomic::Ordering::SeqCst);
    Ok(Reservation::Reserved)
}

fn reserve_unsupported(_: &File, _: u64) -> std::io::Result<Reservation> {
    Ok(Reservation::Unsupported)
}

#[test]
fn a_device_without_the_room_is_lowered_to_what_fits_or_served_from_ram() {
    const BLOCK: usize = 64 * 1024;
    let dir = disk_tempdir();
    for index in 0..32 {
        std::fs::write(block_file(dir.path(), index), b"x").unwrap();
    }
    RESERVE_ROOM.store(12, std::sync::atomic::Ordering::SeqCst);
    let capacity = reserve_block_files(dir.path(), BLOCK, 32 * BLOCK, reserve_with_room).unwrap();
    assert_eq!(capacity, 12 * BLOCK);
    assert!(block_file(dir.path(), 11).exists());
    for index in 12..32 {
        assert!(
            !block_file(dir.path(), index).exists(),
            "block {index} past the room was kept"
        );
    }
    RESERVE_ROOM.store(
        MIN_DEVICE_BLOCK_FILES - 1,
        std::sync::atomic::Ordering::SeqCst,
    );
    let error = reserve_block_files(dir.path(), BLOCK, 32 * BLOCK, reserve_with_room).unwrap_err();
    assert!(
        matches!(error, RangeCacheError::Io(ref e) if e.kind() == std::io::ErrorKind::StorageFull)
    );
    let unsupported =
        reserve_block_files(dir.path(), BLOCK, 32 * BLOCK, reserve_unsupported).unwrap();
    assert_eq!(
        unsupported,
        32 * BLOCK,
        "sparse files when the filesystem cannot reserve"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reserved_device_serves_and_survives_a_restart() {
    use std::os::unix::fs::MetadataExt;
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let config = fault_config(dir.path());
    assert!(config.device.preallocate);
    let blocks = config.disk_capacity_bytes / config.block_size_bytes;
    let cache = populated(dir.path(), &fixture).await;
    let files = block_files(dir.path());
    assert_eq!(files.len(), blocks, "every block file exists from the open");
    for path in &files {
        let meta = std::fs::metadata(path).unwrap();
        assert!(
            meta.blocks() * 512 >= meta.len(),
            "{} is sparse",
            path.display()
        );
    }
    assert_eq!(fixture.read_all(&cache).await, 0, "served from the device");
    let cache = reopened(dir.path(), cache).await;
    assert_eq!(
        fixture.read_all(&cache).await,
        0,
        "reserved files kept their entries"
    );
    cache.close().await.unwrap();
}

/// Exact small reads (node records, index pages) are smaller than a device
/// entry, so they live in the RAM tier only. Backed by device spans, a read
/// evicted from RAM, or read again after a restart, is served from the
/// device; without spans each one goes back to the object store.
async fn small_reads(
    fixture: &Fixture,
    cache: &ImmutableRangeCache,
    reads: &[Range<u64>],
) -> (u64, u64) {
    let mut remote = 0;
    let mut remote_bytes = 0;
    for (location, body) in &fixture.bodies {
        let meta = fixture.store.head(location).await.unwrap();
        let source = PinnedObjectRangeSource::from_meta_with_cache(
            fixture.store.clone(),
            meta,
            Some(cache.clone()),
        )
        .unwrap();
        let got = futures::future::join_all(
            reads
                .iter()
                .map(|range| source.read_range_as(range.clone(), ReadGranularity::Block)),
        )
        .await;
        for (range, got) in reads.iter().zip(got) {
            assert_eq!(
                got.unwrap(),
                body.slice(range.start as usize..range.end as usize),
                "{location} {range:?}"
            );
        }
        remote += source.stats().remote_requests;
        remote_bytes += source.stats().remote_bytes;
        // One object at a time: a burst larger than the submit queue drops
        // device writes by design (see `Fixture::read_all`).
        device_wait(cache).await;
    }
    (remote, remote_bytes)
}

fn small_read_ranges() -> Vec<Range<u64>> {
    // 24 reads of 235 bytes, three to a 16 KiB device unit, one crossing a
    // unit boundary.
    let mut reads: Vec<Range<u64>> = (0..8u64)
        .flat_map(|unit| (0..3u64).map(move |i| unit * PAGE + 1_000 + i * 4_000))
        .map(|start| start..start + 235)
        .collect();
    reads.push(3 * PAGE - 100..3 * PAGE + 135);
    reads
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn small_reads_come_back_from_the_device_after_eviction_and_restart() {
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let reads = small_read_ranges();
    let cache = ImmutableRangeCache::open(fault_config(dir.path()))
        .await
        .unwrap();
    // First pass: GETs of 16 KiB spans (8 units, plus the crossing read's
    // own two-unit span), shared by the reads in flight, not one per read.
    let (first, bytes) = small_reads(&fixture, &cache, &reads).await;
    assert!(
        first < (OBJECTS * reads.len()) as u64 / 2,
        "{first} GETs for {} small reads",
        OBJECTS * reads.len()
    );
    assert!(bytes >= OBJECTS as u64 * 8 * PAGE);
    assert!(cache.device_stats().small_read_span_fetches >= OBJECTS as u64 * 9);
    // 3.8 accounting: one store fetch per GET; the reads that joined a
    // span's GET are misses, not fetches of their own.
    // Every read is one lookup (a read that found its span already
    // persisted by another is a hit).
    let stats = cache.stats();
    assert_eq!(stats.outer_fetches, first, "{stats:?}");
    assert_eq!(
        stats.misses + stats.memory_hits + stats.disk_hits,
        (OBJECTS * reads.len()) as u64,
        "{stats:?}"
    );
    // The RAM tier forgets everything: the device spans answer.
    cache.clear_memory();
    let before = cache.stats();
    let (evicted, _) = small_reads(&fixture, &cache, &reads).await;
    assert_eq!(
        evicted, 0,
        "small reads went back to the store after eviction"
    );
    assert!(cache.device_stats().small_read_span_hits > 0);
    // Each one is counted as a device hit (3.7 counted a miss and a remote
    // fetch, so the device looked unused).
    let after = cache.stats();
    assert_eq!(after.outer_fetches, before.outer_fetches, "{after:?}");
    assert_eq!(after.misses, before.misses, "{after:?}");
    assert_eq!(
        after.disk_hits - before.disk_hits,
        (OBJECTS * reads.len()) as u64,
        "{after:?}"
    );
    // A restart: the device recovers the spans.
    let cache = reopened(dir.path(), cache).await;
    let (restarted, _) = small_reads(&fixture, &cache, &reads).await;
    let stats = cache.stats();
    assert_eq!(
        restarted,
        0,
        "small reads went back to the store after a restart: {stats:?} {:?} capacity {} memory {}",
        cache.device_stats(),
        cache.disk_capacity_bytes(),
        cache.memory_capacity_bytes()
    );
    assert_eq!(
        (stats.outer_fetches, stats.misses, stats.disk_hits),
        (0, 0, (OBJECTS * reads.len()) as u64),
        "{stats:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn without_small_read_spans_every_small_read_is_its_own_get() {
    let dir = disk_tempdir();
    let fixture = Fixture::new().await;
    let reads = small_read_ranges();
    let mut config = fault_config(dir.path());
    config.device.small_read_spans = false;
    let cache = ImmutableRangeCache::open(config).await.unwrap();
    let (first, bytes) = small_reads(&fixture, &cache, &reads).await;
    assert_eq!(first, (OBJECTS * reads.len()) as u64);
    assert_eq!(bytes, (OBJECTS * reads.len() * 235) as u64);
    cache.clear_memory();
    let (evicted, _) = small_reads(&fixture, &cache, &reads).await;
    assert_eq!(evicted, (OBJECTS * reads.len()) as u64);
    assert_eq!(cache.device_stats().small_read_span_hits, 0);
}

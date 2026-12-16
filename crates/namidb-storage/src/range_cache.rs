//! Bounded RAM + NVMe cache for immutable object-store ranges.
//!
//! Object storage remains authoritative. This cache only retains reconstructible
//! byte ranges and can be deleted at any time. The cache key includes the
//! immutable object path, a caller-supplied generation pin (ETag/version), and
//! the exact byte range. Reusing a path for new contents therefore cannot serve
//! stale bytes as long as callers advance the generation pin.
//!
//! The NVMe tier is optional. With no `NAMIDB_NVME_CACHE_PATH` and no explicit
//! RAM page-cache budget, [`shared_range_cache`] returns `None` and the existing
//! storage behaviour is unchanged. When NVMe is enabled, Foyer writes admitted
//! entries on insertion, recovers them after restart, and supplies single-flight
//! misses through [`ImmutableRangeCache::get_or_fetch`].
//!
//! ## Memory accounting
//!
//! `NAMIDB_RAM_PAGE_CACHE_MAX_BYTES` is a request *inside*
//! `NAMIDB_CACHE_MAX_BYTES`. For a hybrid instance its effective assignment is
//! divided between Foyer's resident memory cache and its bounded disk write
//! buffers and a conservative bound for its persistent hash index.
//! `NAMIDB_NVME_CACHE_MAX_BYTES` is an independent on-disk device ceiling.
//! A hybrid cache writes to its device only entries of at least
//! [`DISK_MIN_ENTRY_BYTES`] (or the page size, if smaller), so a large device
//! cannot create an unbounded in-memory index from millions of tiny ranges;
//! smaller entries stay in its memory tier.

use std::fmt;
use std::fs::{File, OpenOptions};
use std::future::Future;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use foyer::{
    BlockEngineConfig, Cache, CacheBuilder, DeviceBuilder, EvictionConfig, FsDeviceBuilder,
    HybridCache, HybridCacheBuilder, HybridCachePolicy, LruConfig, RecoverMode, S3FifoConfig,
    Source,
};
use fs2::FileExt as _;
use futures::{stream, FutureExt, StreamExt, TryStreamExt};
use object_store::path::Path as ObjectPath;
use object_store::{GetOptions, ObjectMeta, ObjectStore, ObjectStoreExt};
use thiserror::Error;
use tokio::sync::Semaphore;

use crate::cache_budget::shared_cache_capacities;

const PAGE_BYTES: usize = 4096;
const CACHE_KEY_FORMAT: &[u8] = b"namidb-immutable-range-v1";
const STORAGE_ENTRY_HEADROOM_BYTES: usize = PAGE_BYTES;
const STORAGE_KEY_BYTES: usize = 102;
const MAX_PARALLEL_PAGE_FETCHES: usize = 16;

/// `NAMIDB_STORE_OBJECT_RANGE_READS`: concurrent page-range and span reads
/// of one pinned object (default [`MAX_PINNED_OBJECT_RANGE_READS`]). Read
/// once. 3.8 W1 measured 64 against 16 with sixteen cold BM25 queries at
/// once on 2 CPUs and a 30 ms store: no waits, but slower queries (mean
/// 10.9 s against 7.7 s), so the default stays.
pub fn object_range_reads() -> usize {
    static READS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *READS.get_or_init(|| {
        object_reads_from_env(OBJECT_RANGE_READS_ENV, MAX_PINNED_OBJECT_RANGE_READS)
    })
}

/// See [`object_range_reads`].
pub const OBJECT_RANGE_READS_ENV: &str = "NAMIDB_STORE_OBJECT_RANGE_READS";
/// See [`object_small_reads`].
pub const OBJECT_SMALL_READS_ENV: &str = "NAMIDB_STORE_OBJECT_SMALL_READS";

/// `NAMIDB_STORE_OBJECT_SMALL_READS`: concurrent block and fine reads of one
/// pinned object, the reads of point-index probes and record confirms
/// (default [`MAX_PINNED_OBJECT_SMALL_READS`]). Read once. Every read still
/// takes a slot of the store-wide read limiter
/// (`NAMIDB_STORE_MAX_INFLIGHT_READS`). rW12-4: a setting so the cap can be
/// raised where `namidb_store_object_cap_waits_total{cap="small"}` shows
/// waits; it never did in the 3.8 runs, so the default stays.
pub fn object_small_reads() -> usize {
    static READS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *READS.get_or_init(|| {
        object_reads_from_env(OBJECT_SMALL_READS_ENV, MAX_PINNED_OBJECT_SMALL_READS)
    })
}

/// A per-object read cap from `name`: 1-1024, `default` when unset, and
/// `default` with a warning when malformed.
fn object_reads_from_env(name: &str, default: usize) -> usize {
    match optional_usize_env(name) {
        Ok(Some(value)) => value.clamp(1, 1024),
        Ok(None) => default,
        Err(error) => {
            tracing::warn!(%error, "ignoring malformed {name}");
            default
        }
    }
}

/// Default number of RAM-tier shards (8 before 3.8), each still at least
/// one largest entry (see [`ImmutableRangeCache::open`]).
pub const DEFAULT_RANGE_CACHE_SHARDS: usize = 64;
/// `NAMIDB_RANGE_CACHE_SHARDS`: RAM-tier shards, 1-1024.
pub const RANGE_CACHE_SHARDS_ENV: &str = "NAMIDB_RANGE_CACHE_SHARDS";
/// `NAMIDB_RANGE_CACHE_EVICTION`: `auto`, `s3fifo` or `lru` (see
/// [`RangeCacheEviction`]).
pub const RANGE_CACHE_EVICTION_ENV: &str = "NAMIDB_RANGE_CACHE_EVICTION";

/// Smallest RAM tier (at open) that [`RangeCacheEviction::Auto`] evicts
/// with S3-FIFO in front of a local store; a smaller one evicts with LRU,
/// as 3.7 did. In front of a remote object store `Auto` is S3-FIFO at every
/// size (see [`StoreLocality`]).
pub const S3FIFO_MIN_RAM_TIER_BYTES: usize = 256 * 1024 * 1024;

/// What kind of store the process's range cache sits in front of, as far
/// as [`RangeCacheEviction::Auto`] is concerned (3.8.0).
///
/// Behind a remote object store a miss costs a request with the store's
/// latency, so the policy with the higher hit ratio wins even when its
/// eviction holds a shard lock longer: on a 1 GiB engine with a 20 ms store
/// (Cohere 40k, k = 100 at 1-16 connections) S3-FIFO answered 5-12% more
/// searches than LRU and issued 11-18% fewer reads per statement. On a local
/// store a miss is cheap and the lock is what limits, so a small tier keeps
/// LRU (8-36% faster there at 16-64 connections).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreLocality {
    /// Not said (an embedding that never called
    /// [`note_primary_store_uri`]): `Auto` chooses by the tier's size alone,
    /// as for a local store.
    Unknown,
    /// `file://` and `memory://` stores.
    Local,
    /// `s3://`, `gs://` and `az://` object stores.
    Remote,
}

impl StoreLocality {
    /// The kind of store a NamiDB storage URI names.
    pub fn of_uri(uri: &str) -> Self {
        let scheme = uri
            .trim()
            .split_once("://")
            .map(|(scheme, _)| scheme.to_ascii_lowercase());
        match scheme.as_deref() {
            Some("file" | "memory") => Self::Local,
            Some("s3" | "gs" | "az") => Self::Remote,
            _ => Self::Unknown,
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::Unknown => 0,
            Self::Local => 1,
            Self::Remote => 2,
        }
    }

    fn from_code(code: u8) -> Self {
        match code {
            1 => Self::Local,
            2 => Self::Remote,
            _ => Self::Unknown,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Local => "local",
            Self::Remote => "remote",
        }
    }
}

static PRIMARY_STORE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Record the store this process serves (the server's `--store`, the first
/// database an embedding opens), before the shared range cache opens: its
/// [`RangeCacheEviction::Auto`] policy follows the kind of store. The first
/// store recorded wins; a URI of no known kind records nothing.
pub fn note_primary_store_uri(uri: &str) {
    let locality = StoreLocality::of_uri(uri);
    if locality != StoreLocality::Unknown {
        let _ =
            PRIMARY_STORE.compare_exchange(0, locality.code(), Ordering::AcqRel, Ordering::Acquire);
    }
}

/// The store recorded by [`note_primary_store_uri`].
pub fn primary_store_locality() -> StoreLocality {
    StoreLocality::from_code(PRIMARY_STORE.load(Ordering::Acquire))
}

/// Eviction policy of the range cache's RAM tier (3.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeCacheEviction {
    /// The default: [`Self::S3Fifo`] in front of a remote object store
    /// ([`StoreLocality::Remote`]) whatever the tier's size, where a miss
    /// costs a request and S3-FIFO's higher hit ratio wins (a 20 ms store:
    /// 5-12% more `k = 100` searches, 11-18% fewer reads). In front of a
    /// local store: [`Self::S3Fifo`] for a RAM tier of at least
    /// [`S3FIFO_MIN_RAM_TIER_BYTES`] when the cache opens, [`Self::Lru`]
    /// below. A small tier is a small part of the working set, so most
    /// lookups miss and every miss inserts a page that evicts another under
    /// its shard's write lock. S3-FIFO's eviction walks its main queue,
    /// re-queueing every entry still marked as read since its last pass,
    /// before it finds one to drop, and the pages of a vector search are
    /// read several times each, so the lock can be held long enough that
    /// readers of the shard wait (a 1 GiB engine, 256 MiB cache maximum,
    /// k = 100 searches at 64 connections: about 350 statements/s with
    /// S3-FIFO, 465-475 with LRU, 392-400 for 3.7).
    Auto,
    /// Least recently used (3.7). Every hit takes its shard's write lock to
    /// move the entry, and so does dropping the hit's handle.
    Lru,
    /// S3-FIFO: a hit takes the shard's read lock and bumps a frequency
    /// counter; a small FIFO queue keeps one-time reads (scans, warm-up)
    /// from pushing out entries read again.
    S3Fifo,
}

impl RangeCacheEviction {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "lru" => Some(Self::Lru),
            "s3fifo" | "s3-fifo" => Some(Self::S3Fifo),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Lru => "lru",
            Self::S3Fifo => "s3fifo",
        }
    }

    /// The policy a RAM tier of `memory_capacity` bytes in front of a
    /// `store` runs with: [`Self::Auto`] picks by the kind of store and the
    /// tier's size, the others are kept.
    pub fn resolve(self, memory_capacity: usize, store: StoreLocality) -> Self {
        match self {
            Self::Auto if store == StoreLocality::Remote => Self::S3Fifo,
            Self::Auto if memory_capacity >= S3FIFO_MIN_RAM_TIER_BYTES => Self::S3Fifo,
            Self::Auto => Self::Lru,
            other => other,
        }
    }

    fn config(self) -> EvictionConfig {
        match self {
            // `open` resolves `Auto` first; LRU is 3.7's policy.
            Self::Lru | Self::Auto => LruConfig::default().into(),
            Self::S3Fifo => S3FifoConfig::default().into(),
        }
    }
}

/// Default RAM-tier eviction policy.
pub const DEFAULT_RANGE_CACHE_EVICTION: RangeCacheEviction = RangeCacheEviction::Auto;

/// Maximum number of authoritative range GETs issued concurrently by one
/// pinned source, including cache misses from overlapping batch reads.
pub const MAX_PINNED_OBJECT_RANGE_READS: usize = 16;

/// Concurrent authoritative GETs one pinned source issues for small reads
/// ([`ReadGranularity::Block`] and [`ReadGranularity::Fine`]), on a gate of
/// their own: each moves at most a block, so a query's scattered row and
/// navigation reads cost one round trip instead of several waves of 16.
pub const MAX_PINNED_OBJECT_SMALL_READS: usize = 128;

/// Span cap of [`PinnedObjectRangeSource::read_blocks_coalesced`].
const COALESCED_SPAN_BYTES: u64 = 8 * 1024 * 1024;
/// Largest gap a coalesced span reads through: at object-store bandwidth
/// half a MiB costs a few milliseconds, one more dependent request tens.
const COALESCED_MAX_GAP_BYTES: u64 = 512 * 1024;

/// Page of [`ReadGranularity::Fine`] reads.
pub const FINE_RANGE_PAGE_BYTES: u64 = 16 * 1024;
/// Largest run [`PinnedObjectRangeSource::read_fine_coalesced`] fetches
/// with one GET: at object-store bandwidth a MiB is a few milliseconds,
/// one more dependent request tens.
pub const FINE_COALESCE_MAX_SPAN_BYTES: u64 = 1024 * 1024;
/// Cached or unneeded fine pages a coalesced run reads through rather than
/// split into two requests.
pub const FINE_COALESCE_MAX_GAP_PAGES: u64 = 2;

/// How a range read maps onto cache entries and authoritative GETs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadGranularity {
    /// Aligned pages of the configured size (`NAMIDB_RANGE_CACHE_PAGE_BYTES`).
    Pages,
    /// The range itself is the entry: for self-contained blocks every reader
    /// requests with exactly the same bounds (a vector navigation page, a
    /// frame header). One GET of exactly those bytes on a miss. Ranges larger
    /// than a small-read entry fall back to [`Self::Pages`].
    Block,
    /// Aligned [`FINE_RANGE_PAGE_BYTES`] pages: scattered small reads such as
    /// individual vector rows, which a large page would amplify many times.
    Fine,
}

/// Largest range [`ReadGranularity::Block`] caches as one entry.
const MAX_BLOCK_READ_BYTES: u64 = 1024 * 1024;
const FOYER_INDEXER_SHARDS: usize = 16;
/// Conservative `HashMap<u64, Index>` capacity, control-byte, allocator and
/// lock overhead per persistent entry.
const FOYER_INDEX_BYTES_PER_ENTRY: usize = 128;
const FOYER_INDEX_SHARD_OVERHEAD_BYTES: usize = PAGE_BYTES;

/// Default RAM request when a complete NVMe configuration is supplied without
/// an explicit `NAMIDB_RAM_PAGE_CACHE_MAX_BYTES`.
/// Requested RAM page tier. It is a share of `NAMIDB_CACHE_MAX_BYTES`, fitted
/// proportionally beside the other tiers (about a third of it by default), so
/// a vector query's quantized navigation pages and a full-text query's posting
/// ranges stay resident across queries instead of costing a round trip each.
/// Every Search-LSM read (V5/VG6 vectors, FT4 postings) goes through this
/// tier; at 15% (3.4.1) a 256 MiB cache held 38 MB, half of a 20k x 1024
/// vector index, and every warm query still paid object-store round trips.
pub const DEFAULT_RAM_PAGE_CACHE_MAX_BYTES: usize = 1536 * 1024 * 1024;
/// Largest range admitted by default.
pub const DEFAULT_RANGE_CACHE_MAX_ENTRY_BYTES: usize = 4 * 1024 * 1024;
/// Canonical fetch/cache page. Normalizing arbitrary reads to this boundary
/// makes adjacent and overlapping requests share one Foyer key and one remote
/// fetch.
pub const DEFAULT_RANGE_CACHE_PAGE_BYTES: usize = 256 * 1024;
/// Default Foyer block size. A block is the disk eviction unit and bounds the
/// largest serialized entry.
pub const DEFAULT_NVME_CACHE_BLOCK_BYTES: usize = 16 * 1024 * 1024;
/// Most block files a device gets from the default block size. Foyer keeps
/// one open file per block for the life of the process, so a 4 TiB device of
/// 16 MiB blocks would hold 262,144 descriptors; larger devices get larger
/// blocks instead ([`default_nvme_block_bytes`]).
pub const DEFAULT_NVME_CACHE_MAX_BLOCK_FILES: usize = 8192;
/// Largest default block size.
const MAX_DEFAULT_NVME_CACHE_BLOCK_BYTES: usize = 1024 * 1024 * 1024;
/// Default concurrency of the device recovery scan at open
/// (`NAMIDB_NVME_CACHE_RECOVER_CONCURRENCY`). Recovery reads one blob index
/// per flushed write buffer; 3.5.4 to 3.6.0 read four at a time.
pub const DEFAULT_NVME_CACHE_RECOVER_CONCURRENCY: usize = 32;
/// Share of the process's open-file limit the block files may hold.
const BLOCK_FILE_SHARE_OF_FD_LIMIT: usize = 2;
/// Marker recording the block size a cache directory was laid out with.
const GEOMETRY_FILE: &str = ".namidb-range-cache-geometry";

/// Default block size for a device of `capacity_bytes`: 16 MiB, doubled
/// (up to 1 GiB) until the device has at most
/// [`DEFAULT_NVME_CACHE_MAX_BLOCK_FILES`] blocks. Every device up to 128 GiB
/// keeps the 3.6.0 block size and therefore its existing contents.
pub fn default_nvme_block_bytes(capacity_bytes: usize) -> usize {
    let mut block = DEFAULT_NVME_CACHE_BLOCK_BYTES;
    while capacity_bytes / block > DEFAULT_NVME_CACHE_MAX_BLOCK_FILES
        && block < MAX_DEFAULT_NVME_CACHE_BLOCK_BYTES
    {
        block *= 2;
    }
    block
}

/// Smallest entry a hybrid cache writes to its device. Smaller entries (index
/// pages, re-rank rows) are cached in its memory tier only; the persistent
/// index is sized for a device full of entries of this size.
pub const DISK_MIN_ENTRY_BYTES: usize = 64 * 1024;
/// Maximum default size of each Foyer write buffer carved from the effective
/// RAM assignment.
pub const DEFAULT_NVME_CACHE_WRITE_BUFFER_BYTES: usize = 16 * 1024 * 1024;
/// Foyer's block engine owns one active and one rotating write buffer.
///
/// `with_buffer_pool_size` configures each buffer, not their aggregate.
const FOYER_WRITE_BUFFER_COUNT: usize = 2;
/// Smallest default write buffer once [`DeviceTierOptions::sized_buffers`]
/// applies.
const MIN_SIZED_WRITE_BUFFER_BYTES: usize = 2 * 1024 * 1024;

/// Whether the device's block files bypass the kernel page cache
/// (`NAMIDB_NVME_CACHE_DIRECT_IO`).
///
/// Buffered device I/O makes the page cache a second, unaccounted RAM cache
/// of the device: on cgroup v2 its pages are charged to the engine's memory
/// limit, so a device of a few GiB pushes a container into direct reclaim.
/// Direct I/O keeps device bytes out of RAM; the RAM tier is the accounted
/// cache. Foyer's device buffers are page-aligned and its offsets and lengths
/// are multiples of 4 KiB, which `O_DIRECT` needs for 512-byte and 4 KiB
/// logical blocks alike; the on-disk format is the same in both modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DirectIoMode {
    /// Probe the directory with an aligned `O_DIRECT` write and read; use
    /// direct I/O when it works, the page cache otherwise (logged).
    #[default]
    Auto,
    /// Require direct I/O: a directory that refuses it is an open failure.
    On,
    /// Buffered device I/O through the page cache (the 3.5.4 behaviour).
    Off,
}

impl DirectIoMode {
    /// Parse `auto`, `on`/`1`/`true` or `off`/`0`/`false` (any case).
    pub fn parse(raw: &str) -> Option<Self> {
        let raw = raw.trim();
        if raw.eq_ignore_ascii_case("auto") {
            Some(Self::Auto)
        } else if ["on", "1", "true"]
            .iter()
            .any(|value| raw.eq_ignore_ascii_case(value))
        {
            Some(Self::On)
        } else if ["off", "0", "false"]
            .iter()
            .any(|value| raw.eq_ignore_ascii_case(value))
        {
            Some(Self::Off)
        } else {
            None
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

/// Environment variable selecting [`DirectIoMode`].
pub const NVME_CACHE_DIRECT_IO_ENV: &str = "NAMIDB_NVME_CACHE_DIRECT_IO";

/// Switch for [`DeviceTierOptions::small_read_spans`].
pub const NVME_CACHE_SMALL_READ_SPANS_ENV: &str = "NAMIDB_NVME_CACHE_SMALL_READ_SPANS";

/// `used` (default, 3.8) or `full` (3.7): how much RAM the range cache
/// reserves for the NVMe tier's persistent index (see
/// [`DeviceTierOptions::index_reservation_by_use`]).
pub const NVME_CACHE_INDEX_RESERVATION_ENV: &str = "NAMIDB_NVME_CACHE_INDEX_RESERVATION";

/// `on` (default) or `off`: back small reads (blocks, fine pages, exact
/// records) with aligned device extents (see
/// [`DeviceTierOptions::small_entry_extents`]).
pub const NVME_CACHE_SMALL_ENTRY_EXTENTS_ENV: &str = "NAMIDB_NVME_CACHE_SMALL_ENTRY_EXTENTS";

/// Length of a device extent (see [`DeviceTierOptions::extent_bytes`]).
pub const NVME_CACHE_EXTENT_BYTES_ENV: &str = "NAMIDB_NVME_CACHE_EXTENT_BYTES";

/// Default device extent: the device's smallest entry. A small read served
/// from the device reads its whole extent, so a larger extent only costs
/// device bandwidth per hit.
pub const DEFAULT_NVME_CACHE_EXTENT_BYTES: usize = DISK_MIN_ENTRY_BYTES;

/// Default headroom above the index's measured size in the by-use
/// reservation ([`RangeCacheConfig::index_reservation_headroom_bytes`]): the
/// index can grow by this much (about half a million entries) before a
/// refresh has to shrink the RAM tier.
pub const DEFAULT_INDEX_RESERVATION_HEADROOM_BYTES: usize = 64 * 1024 * 1024;

/// The by-use reservation is refreshed at most this often.
const INDEX_RESERVATION_REFRESH_MS: u64 = 1_000;

/// Where a read-through's fetch found its bytes (3.8 accounting, see
/// [`ImmutableRangeCache::get_or_fetch_traced`]): an authoritative read.
const FETCH_FROM_STORE: u8 = 0;
/// From a device span on the NVMe tier (no object-store request).
const FETCH_FROM_DEVICE_SPAN: u8 = 1;
/// From a span resident in the RAM tier (no object-store request).
const FETCH_FROM_MEMORY_SPAN: u8 = 2;
/// From an object-store read another reader issued and this one joined.
const FETCH_JOINED: u8 = 3;
/// From span GETs this read led, each already counted as an outer fetch
/// where it was issued (one small read across an extent boundary issues
/// two): a miss, but the read-through must not count it again.
const FETCH_SPANS_COUNTED: u8 = 4;

/// Filled in by a read-through's fetch: one of the `FETCH_*` values.
type FetchOrigin = Arc<std::sync::atomic::AtomicU8>;

fn fetch_origin() -> FetchOrigin {
    Arc::new(std::sync::atomic::AtomicU8::new(FETCH_FROM_STORE))
}

/// Small-read spans in flight at once, per cache. Above it a small read
/// fetches its span without joining the single-flight map (still correct,
/// only possibly a duplicate GET).
const MAX_SMALL_READ_SPAN_FLIGHTS: usize = 4096;

type SpanFlight = futures::future::Shared<futures::future::BoxFuture<'static, Option<Bytes>>>;

/// The device extent(s) of a small read: one, or two adjacent ones when it
/// crosses an extent boundary.
type ExtentPair = (Range<u64>, Option<Range<u64>>);

/// What a small read's device-span fetch needs (see
/// [`ImmutableRangeCache::small_read_from_spans`]).
#[derive(Clone)]
struct SpanRead {
    store: Arc<dyn ObjectStore>,
    location: ObjectPath,
    generation: PinnedObjectGeneration,
    object_size: u64,
    span: Range<u64>,
    path: String,
    token: String,
    remote_limit: Option<Arc<Semaphore>>,
    /// Which per-object gate `remote_limit` is (for wait accounting).
    gate_kind: crate::statement_waits::WaitKind,
    counters: Option<Arc<PinnedObjectRangeCounters>>,
}

/// In-flight device-span fetches by storage key, so concurrent small reads
/// that miss inside one span share one GET of it. One map per cache: the
/// GET's leader writes the span to its own cache's device, so a read of
/// another cache that joined it would get its bytes but leave its own
/// device without the span, and go back to the store after an eviction or
/// a restart. Storage keys do not name the cache (two caches over stores
/// that hold the same paths and e-tags have equal keys), so a process-wide
/// map let such caches join each other's GETs (in 3.7.0 too: the
/// range-cache restart test failed about one run in ten when other fault
/// tests of the same process read the same fixture at the same time).
type SpanFlights = Arc<std::sync::Mutex<std::collections::HashMap<String, SpanFlight>>>;

/// Device-tier behaviour of a hybrid cache. Every switch defaults to the 3.6
/// behaviour; turning one off restores what 3.5.4 did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceTierOptions {
    /// Device I/O mode (`NAMIDB_NVME_CACHE_DIRECT_IO`, default `auto`).
    pub direct_io: DirectIoMode,
    /// Serve a RAM-resident entry of a device-eligible key with a plain
    /// memory lookup. Foyer's hybrid read-through re-enqueues every memory
    /// hit of such a key for the device under write-on-insertion, which
    /// rewrote hot pages on every hit and kept the submit queue full, so
    /// newly fetched pages were dropped instead of persisted
    /// (`NAMIDB_NVME_CACHE_MEMORY_FIRST=0` restores the hybrid read-through).
    pub memory_first_hits: bool,
    /// Persist warm-up spans on the device only, never in the RAM tier,
    /// whose blocks already hold the same bytes; a span read back from the
    /// device is not kept resident either
    /// (`NAMIDB_NVME_CACHE_SPAN_DISK_ONLY=0` keeps them resident).
    pub span_disk_only: bool,
    /// Default write buffers of a sixteenth of the RAM share (2-16 MiB)
    /// instead of a quarter, a submit queue of two buffers, and no device
    /// entry larger than one write buffer holds, which the device dropped
    /// (`NAMIDB_NVME_CACHE_SIZING=v354` restores the 3.5.4 sizing).
    pub sized_buffers: bool,
    /// Blob indexes the recovery scan reads at once when the device opens
    /// (`NAMIDB_NVME_CACHE_RECOVER_CONCURRENCY`, default
    /// [`DEFAULT_NVME_CACHE_RECOVER_CONCURRENCY`]; 4 before 3.6.1).
    pub recover_concurrency: usize,
    /// Reserve the device's disk space when it opens
    /// (`NAMIDB_NVME_CACHE_PREALLOCATE`, default on). Foyer creates sparse
    /// block files, so a filesystem that fills up fails device writes with
    /// `ENOSPC`, and Foyer 0.22 aborts the process on the second block
    /// write after one fails (`BlockManager::on_writing_finish` asserts a
    /// block it already made evictable). Reserved files never fail a write
    /// for space; a device that does not fit is lowered to the space there
    /// is, or served from RAM.
    pub preallocate: bool,
    /// Back a small read (one too small for the device, such as an exact
    /// node record or a 4 KiB index page) with the device-sized span that
    /// holds it: a miss reads the span from the device, or fetches the span
    /// once and writes it to the device only, and the small read is sliced
    /// from it. Small entries live in the RAM tier alone, so without this a
    /// restart, or an eviction from a small RAM tier, sends every one of
    /// them back to the object store (`NAMIDB_NVME_CACHE_SMALL_READ_SPANS=0`
    /// fetches exactly the small range, as before 3.7).
    pub small_read_spans: bool,
    /// Reserve RAM for the device's persistent index by what the device
    /// holds (the entries Foyer's index has, plus a margin and headroom),
    /// never more than the full-device bound, instead of always reserving
    /// the full-device bound (3.8). A 3.4 TB device reserved 6.7 GB of a
    /// 15.4 GB RAM tier for an index that held a few hundred MB worth of
    /// entries; the RAM tier gets that back and shrinks only as the device
    /// fills (`NAMIDB_NVME_CACHE_INDEX_RESERVATION=full` restores 3.7).
    pub index_reservation_by_use: bool,
    /// Back every small read (posting blocks, vector re-rank pages, index
    /// pages, exact records) with the aligned device extent that holds it
    /// (3.8). An object is cut into extents of
    /// [`RangeCacheConfig::extent_unit_bytes`] at fixed offsets (the last
    /// one also takes the tail), so every reader of a byte uses one device
    /// key for it. A small read that misses RAM is looked up in its
    /// extent(s) on the device, read without being admitted to the RAM
    /// tier; a store read of small entries is widened to extent boundaries
    /// and the extents it covers are written to the device only. 3.7 backed
    /// only exact small reads, with spans widened around each read (two
    /// keys, 64 and 128 KiB, could hold the same bytes) whose device reads
    /// went through the RAM tier, and coalesced posting-block and fine-page
    /// reads never used the device (`NAMIDB_NVME_CACHE_SMALL_ENTRY_EXTENTS=off`
    /// restores 3.7). Needs [`Self::small_read_spans`].
    pub small_entry_extents: bool,
    /// Extent length (`NAMIDB_NVME_CACHE_EXTENT_BYTES`, default
    /// [`DEFAULT_NVME_CACHE_EXTENT_BYTES`]); never below the device's
    /// smallest entry.
    pub extent_bytes: usize,
}

impl Default for DeviceTierOptions {
    fn default() -> Self {
        Self {
            direct_io: DirectIoMode::Auto,
            memory_first_hits: true,
            span_disk_only: true,
            sized_buffers: true,
            recover_concurrency: DEFAULT_NVME_CACHE_RECOVER_CONCURRENCY,
            preallocate: true,
            small_read_spans: true,
            index_reservation_by_use: true,
            small_entry_extents: true,
            extent_bytes: DEFAULT_NVME_CACHE_EXTENT_BYTES,
        }
    }
}

impl DeviceTierOptions {
    /// Exactly the 3.5.4 device tier.
    pub fn v354() -> Self {
        Self {
            direct_io: DirectIoMode::Off,
            memory_first_hits: false,
            span_disk_only: false,
            sized_buffers: false,
            recover_concurrency: 4,
            preallocate: false,
            small_read_spans: false,
            index_reservation_by_use: false,
            small_entry_extents: false,
            extent_bytes: DEFAULT_NVME_CACHE_EXTENT_BYTES,
        }
    }

    /// Resolve from the environment (`NAMIDB_NVME_CACHE_DIRECT_IO`,
    /// `NAMIDB_NVME_CACHE_MEMORY_FIRST`, `NAMIDB_NVME_CACHE_SPAN_DISK_ONLY`,
    /// `NAMIDB_NVME_CACHE_SIZING`).
    pub fn from_env() -> Result<Self, RangeCacheError> {
        let mut options = Self::default();
        if let Some(raw) = optional_nonempty_env(NVME_CACHE_DIRECT_IO_ENV)? {
            options.direct_io = DirectIoMode::parse(&raw).ok_or_else(|| {
                RangeCacheError::Configuration(format!(
                    "{NVME_CACHE_DIRECT_IO_ENV} must be auto, on or off, got {raw:?}"
                ))
            })?;
        }
        if let Some(value) = optional_switch_env("NAMIDB_NVME_CACHE_MEMORY_FIRST")? {
            options.memory_first_hits = value;
        }
        if let Some(value) = optional_switch_env("NAMIDB_NVME_CACHE_SPAN_DISK_ONLY")? {
            options.span_disk_only = value;
        }
        if let Some(value) = optional_switch_env("NAMIDB_NVME_CACHE_PREALLOCATE")? {
            options.preallocate = value;
        }
        if let Some(value) = optional_switch_env(NVME_CACHE_SMALL_READ_SPANS_ENV)? {
            options.small_read_spans = value;
        }
        if let Some(value) = optional_switch_env(NVME_CACHE_SMALL_ENTRY_EXTENTS_ENV)? {
            options.small_entry_extents = value;
        }
        if let Some(value) = optional_usize_env(NVME_CACHE_EXTENT_BYTES_ENV)? {
            if value == 0 || value > 64 * 1024 * 1024 {
                return Err(RangeCacheError::Configuration(format!(
                    "{NVME_CACHE_EXTENT_BYTES_ENV} must be between 1 and 67108864, got {value}"
                )));
            }
            options.extent_bytes = value;
        }
        if let Some(value) = optional_usize_env("NAMIDB_NVME_CACHE_RECOVER_CONCURRENCY")? {
            options.recover_concurrency = value.clamp(1, 1024);
        }
        if let Some(raw) = optional_nonempty_env(NVME_CACHE_INDEX_RESERVATION_ENV)? {
            options.index_reservation_by_use = match raw.trim().to_ascii_lowercase().as_str() {
                "used" => true,
                "full" => false,
                _ => {
                    return Err(RangeCacheError::Configuration(format!(
                        "{NVME_CACHE_INDEX_RESERVATION_ENV} must be used or full, got {raw:?}"
                    )))
                }
            };
        }
        if let Some(raw) = optional_nonempty_env("NAMIDB_NVME_CACHE_SIZING")? {
            options.sized_buffers = match raw.to_ascii_lowercase().as_str() {
                "v354" => false,
                "v36" => true,
                _ => {
                    return Err(RangeCacheError::Configuration(format!(
                        "NAMIDB_NVME_CACHE_SIZING must be v36 or v354, got {raw:?}"
                    )))
                }
            };
        }
        Ok(options)
    }
}

/// Immutable object identity and exact half-open byte range.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ImmutableRangeKey {
    object_path: String,
    generation: String,
    range: Range<u64>,
}

impl ImmutableRangeKey {
    /// Create a key pinned to an object-store generation (ETag/version).
    pub fn new(
        object_path: impl Into<String>,
        generation: impl Into<String>,
        range: Range<u64>,
    ) -> Result<Self, RangeCacheError> {
        let key = Self {
            object_path: object_path.into(),
            generation: generation.into(),
            range,
        };
        key.validate()?;
        Ok(key)
    }

    /// Create a key for a path whose name itself is immutable (for example an
    /// UUID-addressed SST). This explicit constructor avoids silently omitting
    /// the generation from mutable object paths.
    pub fn from_immutable_path(
        object_path: impl Into<String>,
        range: Range<u64>,
    ) -> Result<Self, RangeCacheError> {
        Self::new(object_path, "immutable-path-v1", range)
    }

    pub fn object_path(&self) -> &str {
        &self.object_path
    }

    pub fn generation(&self) -> &str {
        &self.generation
    }

    pub fn range(&self) -> Range<u64> {
        self.range.clone()
    }

    pub fn len(&self) -> u64 {
        self.range.end - self.range.start
    }

    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    fn validate(&self) -> Result<(), RangeCacheError> {
        if self.object_path.is_empty() {
            return Err(RangeCacheError::InvalidKey(
                "object path must not be empty".into(),
            ));
        }
        if self.generation.is_empty() {
            return Err(RangeCacheError::InvalidKey(
                "generation pin must not be empty".into(),
            ));
        }
        if self.range.start >= self.range.end {
            return Err(RangeCacheError::InvalidKey(format!(
                "range must be non-empty and ordered, got {}..{}",
                self.range.start, self.range.end
            )));
        }
        usize::try_from(self.len()).map_err(|_| {
            RangeCacheError::InvalidKey(format!(
                "range length {} does not fit this platform",
                self.len()
            ))
        })?;
        Ok(())
    }
}

/// Generation precondition used both in the persistent cache key and the
/// authoritative object-store request.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PinnedObjectGeneration {
    /// Native object-store version ID.
    Version(String),
    /// HTTP entity tag, enforced with `If-Match`.
    ETag(String),
    /// The object path itself is content-addressed/immutable. No remote
    /// precondition is necessary, but this explicit variant documents that
    /// the caller has made that guarantee.
    ImmutablePath,
}

impl PinnedObjectGeneration {
    /// Prefer a native version ID, otherwise use ETag. Mutable objects with
    /// neither cannot be safely persisted in a cross-restart cache.
    pub fn from_meta(meta: &ObjectMeta) -> Result<Self, RangeCacheError> {
        if let Some(version) = meta.version.as_ref().filter(|value| !value.is_empty()) {
            return Ok(Self::Version(version.clone()));
        }
        if let Some(etag) = meta.e_tag.as_ref().filter(|value| !value.is_empty()) {
            return Ok(Self::ETag(etag.clone()));
        }
        Err(RangeCacheError::InvalidKey(format!(
            "object {} has neither version nor ETag; use ImmutablePath only for a \
             content-addressed path",
            meta.location
        )))
    }

    fn cache_token(&self) -> Result<String, RangeCacheError> {
        match self {
            Self::Version(version) if !version.is_empty() => Ok(format!("version:{version}")),
            Self::ETag(etag) if !etag.is_empty() => Ok(format!("etag:{etag}")),
            Self::ImmutablePath => Ok("immutable-path-v1".into()),
            Self::Version(_) => Err(RangeCacheError::InvalidKey(
                "object version must not be empty".into(),
            )),
            Self::ETag(_) => Err(RangeCacheError::InvalidKey(
                "object ETag must not be empty".into(),
            )),
        }
    }

    fn get_options(&self, range: Range<u64>) -> GetOptions {
        let options = GetOptions::new().with_range(Some(range));
        match self {
            Self::Version(version) => options.with_version(Some(version.clone())),
            Self::ETag(etag) => options.with_if_match(Some(etag.clone())),
            Self::ImmutablePath => options,
        }
    }
}

fn validate_get_result(
    result: &object_store::GetResult,
    location: &ObjectPath,
    generation: &PinnedObjectGeneration,
    object_size: u64,
    expected_range: &Range<u64>,
) -> Result<(), RangeCacheError> {
    if result.meta.location != *location {
        return Err(RangeCacheError::ResponseValidation(format!(
            "authoritative range response location {} != requested {}",
            result.meta.location, location
        )));
    }
    if result.meta.size != object_size {
        return Err(RangeCacheError::ResponseValidation(format!(
            "authoritative range response object size {} != pinned {object_size} for {}",
            result.meta.size, location
        )));
    }
    if result.range != *expected_range {
        return Err(RangeCacheError::ResponseValidation(format!(
            "authoritative range response {}..{} != requested {}..{} for {}",
            result.range.start,
            result.range.end,
            expected_range.start,
            expected_range.end,
            location
        )));
    }
    match generation {
        PinnedObjectGeneration::Version(expected) => {
            if result.meta.version.as_deref() != Some(expected.as_str()) {
                return Err(RangeCacheError::ResponseValidation(format!(
                    "authoritative range response version {:?} != pinned {:?} for {}",
                    result.meta.version, expected, location
                )));
            }
        }
        PinnedObjectGeneration::ETag(expected) => {
            if result.meta.e_tag.as_deref() != Some(expected.as_str()) {
                return Err(RangeCacheError::ResponseValidation(format!(
                    "authoritative range response ETag {:?} != pinned {:?} for {}",
                    result.meta.e_tag, expected, location
                )));
            }
        }
        PinnedObjectGeneration::ImmutablePath => {}
    }
    Ok(())
}

/// Complete configuration for one immutable range cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeCacheConfig {
    /// Total effective RAM assignment. For a hybrid cache this includes
    /// both Foyer write buffers; the remainder is the resident memory cache.
    pub ram_budget_bytes: usize,
    /// Optional persistent cache directory.
    pub disk_path: Option<PathBuf>,
    /// Fixed Foyer device capacity. Must be zero without `disk_path`.
    pub disk_capacity_bytes: usize,
    /// Maximum admitted payload bytes.
    pub max_entry_bytes: usize,
    /// Canonical aligned object-store range size used by
    /// [`ImmutableRangeCache::read_object_range`].
    pub page_size_bytes: usize,
    /// Foyer disk eviction unit and serialized-entry ceiling.
    pub block_size_bytes: usize,
    /// Size of each active/rotating disk write buffer. Both are carved from
    /// `ram_budget_bytes`.
    pub write_buffer_bytes: usize,
    /// Stable deployment/store namespace mixed into every on-disk key.
    pub key_namespace: String,
    /// Device-tier behaviour (ignored without `disk_path`).
    pub device: DeviceTierOptions,
    /// Smallest entry written to the device
    /// (`NAMIDB_NVME_CACHE_MIN_ENTRY_BYTES`, default [`DISK_MIN_ENTRY_BYTES`]).
    /// Smaller entries stay in RAM; the persistent index is reserved for a
    /// device full of entries of this size.
    pub device_min_entry_bytes: usize,
    /// Most RAM-tier shards (`NAMIDB_RANGE_CACHE_SHARDS`, default
    /// [`DEFAULT_RANGE_CACHE_SHARDS`]); fewer when the tier is too small for
    /// that many shards of one largest entry each.
    pub memory_shards: usize,
    /// RAM-tier eviction policy (`NAMIDB_RANGE_CACHE_EVICTION`, default
    /// [`DEFAULT_RANGE_CACHE_EVICTION`]); [`ImmutableRangeCache::open`]
    /// resolves [`RangeCacheEviction::Auto`] by [`Self::store`] and the
    /// tier's size.
    pub eviction: RangeCacheEviction,
    /// The kind of store the cache fronts (default: what
    /// [`note_primary_store_uri`] recorded when the configuration was built).
    pub store: StoreLocality,
    /// Headroom of the by-use persistent-index reservation above what the
    /// index measures (default [`DEFAULT_INDEX_RESERVATION_HEADROOM_BYTES`]).
    pub index_reservation_headroom_bytes: usize,
}

impl RangeCacheConfig {
    /// Construct a bounded memory-only range cache.
    pub fn memory_only(ram_budget_bytes: usize) -> Self {
        let max_entry_bytes = DEFAULT_RANGE_CACHE_MAX_ENTRY_BYTES.min(ram_budget_bytes);
        Self {
            ram_budget_bytes,
            disk_path: None,
            disk_capacity_bytes: 0,
            max_entry_bytes,
            page_size_bytes: DEFAULT_RANGE_CACHE_PAGE_BYTES.min(max_entry_bytes),
            block_size_bytes: 0,
            write_buffer_bytes: 0,
            key_namespace: "default".into(),
            device: DeviceTierOptions::default(),
            device_min_entry_bytes: DISK_MIN_ENTRY_BYTES,
            memory_shards: DEFAULT_RANGE_CACHE_SHARDS,
            eviction: DEFAULT_RANGE_CACHE_EVICTION,
            store: primary_store_locality(),
            index_reservation_headroom_bytes: DEFAULT_INDEX_RESERVATION_HEADROOM_BYTES,
        }
    }

    /// Construct a hybrid range cache with production defaults.
    pub fn hybrid(
        ram_budget_bytes: usize,
        disk_path: impl Into<PathBuf>,
        disk_capacity_bytes: usize,
    ) -> Self {
        Self::hybrid_with(
            ram_budget_bytes,
            disk_path,
            disk_capacity_bytes,
            DeviceTierOptions::default(),
        )
    }

    /// [`Self::hybrid`] with explicit device-tier behaviour.
    pub fn hybrid_with(
        ram_budget_bytes: usize,
        disk_path: impl Into<PathBuf>,
        disk_capacity_bytes: usize,
        device: DeviceTierOptions,
    ) -> Self {
        let write_buffer_bytes = default_write_buffer_bytes(ram_budget_bytes, device.sized_buffers);
        Self {
            ram_budget_bytes,
            disk_path: Some(disk_path.into()),
            disk_capacity_bytes,
            max_entry_bytes: DEFAULT_RANGE_CACHE_MAX_ENTRY_BYTES,
            page_size_bytes: DEFAULT_RANGE_CACHE_PAGE_BYTES,
            block_size_bytes: default_nvme_block_bytes(disk_capacity_bytes),
            write_buffer_bytes,
            // Persistent data can outlive one store client. Force callers to
            // provide an identity that includes deployment/bucket.
            key_namespace: String::new(),
            device,
            device_min_entry_bytes: DISK_MIN_ENTRY_BYTES,
            memory_shards: DEFAULT_RANGE_CACHE_SHARDS,
            eviction: DEFAULT_RANGE_CACHE_EVICTION,
            store: primary_store_locality(),
            index_reservation_headroom_bytes: DEFAULT_INDEX_RESERVATION_HEADROOM_BYTES,
        }
    }

    /// Resolve configuration from the environment and the already-scaled
    /// process cache plan.
    ///
    /// The NVMe path and capacity are a pair. Supplying only one is rejected
    /// rather than accidentally allocating 80% of the filesystem (Foyer's
    /// direct default when no capacity is specified).
    pub fn from_env() -> Result<Option<Self>, RangeCacheError> {
        let ram_budget_bytes = shared_cache_capacities().range_page_capacity_bytes();
        let disk_path = optional_nonempty_env("NAMIDB_NVME_CACHE_PATH")?.map(PathBuf::from);
        let disk_capacity = optional_usize_env("NAMIDB_NVME_CACHE_MAX_BYTES")?;
        let disk_capacity_bytes = disk_capacity.unwrap_or(0);

        match (&disk_path, disk_capacity_bytes) {
            (None, 0) if ram_budget_bytes == 0 => return Ok(None),
            (None, 0) => {}
            (Some(_), 0) => {
                return Err(RangeCacheError::Configuration(
                    "NAMIDB_NVME_CACHE_PATH requires a non-zero \
                     NAMIDB_NVME_CACHE_MAX_BYTES"
                        .into(),
                ));
            }
            (None, _) => {
                return Err(RangeCacheError::Configuration(
                    "NAMIDB_NVME_CACHE_MAX_BYTES requires NAMIDB_NVME_CACHE_PATH".into(),
                ));
            }
            (Some(_), _) if ram_budget_bytes == 0 => {
                // Respect NAMIDB_CACHE_MAX_BYTES=0 and proportional plans that
                // assign no bytes to this optional tier.
                tracing::warn!(
                    disk_capacity_bytes,
                    "NVMe range cache disabled because its effective RAM assignment is zero"
                );
                return Ok(None);
            }
            (Some(_), _) => {}
        }

        let explicit_max_entry = optional_usize_env("NAMIDB_RANGE_CACHE_MAX_ENTRY_BYTES")?;
        let max_entry_bytes = explicit_max_entry.unwrap_or_else(|| {
            if disk_path.is_some() {
                DEFAULT_RANGE_CACHE_MAX_ENTRY_BYTES
            } else {
                DEFAULT_RANGE_CACHE_MAX_ENTRY_BYTES.min(ram_budget_bytes)
            }
        });
        let page_size_bytes = optional_usize_env("NAMIDB_RANGE_CACHE_PAGE_BYTES")?
            .unwrap_or_else(|| DEFAULT_RANGE_CACHE_PAGE_BYTES.min(max_entry_bytes));
        let block_size_bytes = if disk_path.is_some() {
            optional_usize_env("NAMIDB_NVME_CACHE_BLOCK_BYTES")?
                .unwrap_or_else(|| default_nvme_block_bytes(disk_capacity_bytes))
        } else {
            0
        };
        let device = DeviceTierOptions::from_env()?;
        let write_buffer_bytes = if disk_path.is_some() {
            optional_usize_env("NAMIDB_NVME_CACHE_WRITE_BUFFER_BYTES")?.unwrap_or_else(|| {
                default_write_buffer_bytes(ram_budget_bytes, device.sized_buffers)
            })
        } else {
            0
        };
        let key_namespace = match (
            disk_path.is_some(),
            optional_nonempty_env("NAMIDB_RANGE_CACHE_NAMESPACE")?,
        ) {
            (true, Some(namespace)) => namespace,
            (true, None) => {
                return Err(RangeCacheError::Configuration(
                    "NAMIDB_RANGE_CACHE_NAMESPACE is required with \
                     NAMIDB_NVME_CACHE_PATH; use a stable deployment+bucket identity"
                        .into(),
                ));
            }
            (false, Some(namespace)) => namespace,
            (false, None) => "memory-only".into(),
        };

        let config = Self {
            ram_budget_bytes,
            disk_path,
            disk_capacity_bytes,
            max_entry_bytes,
            page_size_bytes,
            block_size_bytes,
            write_buffer_bytes,
            key_namespace,
            device,
            device_min_entry_bytes: optional_usize_env("NAMIDB_NVME_CACHE_MIN_ENTRY_BYTES")?
                .unwrap_or(DISK_MIN_ENTRY_BYTES),
            memory_shards: optional_usize_env(RANGE_CACHE_SHARDS_ENV)?
                .unwrap_or(DEFAULT_RANGE_CACHE_SHARDS)
                .clamp(1, 1024),
            eviction: match optional_nonempty_env(RANGE_CACHE_EVICTION_ENV)? {
                Some(raw) => RangeCacheEviction::parse(&raw).ok_or_else(|| {
                    RangeCacheError::Configuration(format!(
                        "{RANGE_CACHE_EVICTION_ENV} must be auto, s3fifo or lru, got {raw:?}"
                    ))
                })?,
                None => DEFAULT_RANGE_CACHE_EVICTION,
            },
            store: primary_store_locality(),
            index_reservation_headroom_bytes: DEFAULT_INDEX_RESERVATION_HEADROOM_BYTES,
        };
        let mut config = config;
        if degrade_to_memory_enabled() {
            config.clamp_disk_capacity_to_index_room();
        }
        config.validate()?;
        Ok(Some(config))
    }

    /// Lower an NVMe capacity whose full-device persistent index and write
    /// buffers would take more than half of the RAM budget to the largest
    /// capacity whose reservation takes at most half of it. 3.7 lowered only
    /// a capacity whose reservation did not fit at all (which
    /// [`Self::validate`] rejects, and which 3.5.4 turned into a failure of
    /// every ranged read); 3.8 keeps at least half of the budget for RAM
    /// pages even when the device is full of its smallest entries. A
    /// configuration that already fits is left alone. Returns the requested
    /// capacity when it was lowered; a budget too small for any device
    /// leaves the configuration invalid (the shared cache then runs from RAM
    /// only).
    pub fn clamp_disk_capacity_to_index_room(&mut self) -> Option<usize> {
        if self.disk_path.is_none() || self.disk_capacity_bytes == 0 {
            return None;
        }
        let reserved = self
            .write_buffer_reservation_bytes()
            .saturating_add(self.disk_index_estimate_bytes());
        if reserved <= self.ram_budget_bytes / 2 {
            return None;
        }
        let index_room = (self.ram_budget_bytes / 2)
            .saturating_sub(self.write_buffer_reservation_bytes())
            .saturating_sub(FOYER_INDEXER_SHARDS.saturating_mul(FOYER_INDEX_SHARD_OVERHEAD_BYTES));
        let entries = index_room / FOYER_INDEX_BYTES_PER_ENTRY;
        let block = self.block_size_bytes.max(PAGE_BYTES);
        let capacity = align_down(entries.saturating_mul(self.disk_min_entry_bytes()), block);
        let minimum_device = block.saturating_mul(8);
        if capacity < minimum_device || capacity >= self.disk_capacity_bytes {
            return None;
        }
        let requested = self.disk_capacity_bytes;
        self.disk_capacity_bytes = capacity;
        tracing::warn!(
            requested_bytes = requested,
            effective_bytes = capacity,
            ram_budget_bytes = self.ram_budget_bytes,
            min_entry_bytes = self.disk_min_entry_bytes(),
            "NVMe range-cache capacity lowered so that a full device's index \
             takes at most half of the RAM budget; raise \
             NAMIDB_RAM_PAGE_CACHE_MAX_BYTES or NAMIDB_NVME_CACHE_MIN_ENTRY_BYTES \
             (the index costs about 128 bytes per smallest entry) to use more of it"
        );
        Some(requested)
    }

    /// RAM to reserve for the persistent index when it holds `entries`
    /// entries in tables of about `heap_bytes` (3.8,
    /// [`DeviceTierOptions::index_reservation_by_use`]): the larger of
    /// 128 bytes per entry and the measured tables, plus a quarter, plus
    /// [`Self::index_reservation_headroom_bytes`], never more than the full-device
    /// bound [`Self::disk_index_estimate_bytes`]. Without by-use sizing, or
    /// without a device, the full-device bound.
    pub fn index_reservation_for(&self, entries: usize, heap_bytes: usize) -> usize {
        let full = self.disk_index_estimate_bytes();
        if !self.device.index_reservation_by_use || full == 0 {
            return full;
        }
        let measured = entries
            .saturating_mul(FOYER_INDEX_BYTES_PER_ENTRY)
            .max(heap_bytes);
        measured
            .saturating_add(measured / 4)
            .saturating_add(self.index_reservation_headroom_bytes)
            .saturating_add(FOYER_INDEXER_SHARDS.saturating_mul(FOYER_INDEX_SHARD_OVERHEAD_BYTES))
            .min(full)
    }

    /// RAM pages left when `index_reserved` bytes are reserved for the
    /// persistent index next to both write buffers.
    pub fn memory_capacity_with_index(&self, index_reserved: usize) -> usize {
        self.ram_budget_bytes
            .saturating_sub(self.write_buffer_reservation_bytes())
            .saturating_sub(index_reserved)
    }

    /// Conservative bytes reserved for Foyer's persistent hash index.
    pub fn disk_index_estimate_bytes(&self) -> usize {
        if self.disk_path.is_none() || self.disk_capacity_bytes == 0 || self.page_size_bytes == 0 {
            return 0;
        }
        self.disk_capacity_bytes
            .div_ceil(self.disk_min_entry_bytes())
            .saturating_mul(FOYER_INDEX_BYTES_PER_ENTRY)
            .saturating_add(FOYER_INDEXER_SHARDS.saturating_mul(FOYER_INDEX_SHARD_OVERHEAD_BYTES))
    }

    /// Smallest entry written to the device: [`DISK_MIN_ENTRY_BYTES`], or the
    /// page size when pages are smaller.
    pub fn disk_min_entry_bytes(&self) -> usize {
        self.device_min_entry_bytes.min(self.page_size_bytes).max(1)
    }

    /// Length of a device extent (3.8, see
    /// [`DeviceTierOptions::small_entry_extents`]): the configured extent,
    /// never below the device's smallest entry.
    pub fn extent_unit_bytes(&self) -> usize {
        self.device.extent_bytes.max(self.disk_min_entry_bytes())
    }

    /// The device extent of an object of `object_size` bytes that holds
    /// byte `offset` (3.8). Extents are [`RangeCacheConfig::extent_unit_bytes`]
    /// long and start at multiples of it; the last one runs to the end of
    /// the object, so it also takes the tail (up to twice the unit). `None`
    /// for an object shorter than one unit, or when that extent could not
    /// be a device entry.
    pub fn extent_at(&self, offset: u64, object_size: u64) -> Option<Range<u64>> {
        let unit = self.extent_unit_bytes() as u64;
        let full = object_size / unit;
        if full == 0 || offset >= object_size {
            return None;
        }
        let index = (offset / unit).min(full - 1);
        let start = index * unit;
        let end = if index + 1 == full {
            object_size
        } else {
            start + unit
        };
        let len = usize::try_from(end - start).ok()?;
        if len < self.disk_min_entry_bytes()
            || len > self.disk_max_entry_bytes()
            || len > self.max_entry_bytes
        {
            return None;
        }
        Some(start..end)
    }

    /// Largest entry written to the device: the max entry, but never more
    /// than one write buffer holds (Foyer drops an entry its buffer cannot
    /// take) once [`DeviceTierOptions::sized_buffers`] applies. Larger
    /// entries stay in the memory tier.
    pub fn disk_max_entry_bytes(&self) -> usize {
        if !self.device.sized_buffers || self.disk_path.is_none() {
            return self.max_entry_bytes;
        }
        self.max_entry_bytes.min(
            self.write_buffer_bytes
                .saturating_sub(STORAGE_ENTRY_HEADROOM_BYTES)
                .max(1),
        )
    }

    /// Foyer's submit-queue threshold: two write buffers (Foyer's own
    /// default) with [`DeviceTierOptions::sized_buffers`], one before.
    fn submit_queue_threshold_bytes(&self) -> usize {
        if self.device.sized_buffers {
            self.write_buffer_bytes.saturating_mul(2)
        } else {
            self.write_buffer_bytes
        }
    }

    pub fn write_buffer_reservation_bytes(&self) -> usize {
        self.write_buffer_bytes
            .saturating_mul(FOYER_WRITE_BUFFER_COUNT)
    }

    /// Bytes available to Foyer's resident entries after reserving both disk
    /// write buffers and the conservative persistent-index bound: the
    /// smallest RAM tier the cache ever runs with. With by-use index
    /// sizing, [`ImmutableRangeCache::memory_capacity_bytes`] is the tier
    /// in effect now.
    pub fn memory_capacity_bytes(&self) -> usize {
        self.ram_budget_bytes
            .saturating_sub(self.write_buffer_reservation_bytes())
            .saturating_sub(self.disk_index_estimate_bytes())
    }

    pub fn is_hybrid(&self) -> bool {
        self.disk_path.is_some()
    }

    pub fn validate(&self) -> Result<(), RangeCacheError> {
        if self.ram_budget_bytes == 0 {
            return Err(RangeCacheError::Configuration(
                "range cache RAM budget must be non-zero".into(),
            ));
        }
        if self.max_entry_bytes == 0 {
            return Err(RangeCacheError::Configuration(
                "range cache max entry bytes must be non-zero".into(),
            ));
        }
        if self.page_size_bytes < PAGE_BYTES {
            return Err(RangeCacheError::Configuration(format!(
                "range cache page bytes must be at least {PAGE_BYTES}"
            )));
        }
        if !self.page_size_bytes.is_multiple_of(PAGE_BYTES) {
            return Err(RangeCacheError::Configuration(format!(
                "range cache page bytes must be aligned to {PAGE_BYTES}"
            )));
        }
        if self.page_size_bytes > self.max_entry_bytes {
            return Err(RangeCacheError::Configuration(format!(
                "range cache page size {} exceeds max entry {}",
                self.page_size_bytes, self.max_entry_bytes
            )));
        }
        if self.key_namespace.is_empty() {
            return Err(RangeCacheError::Configuration(
                "range cache namespace must not be empty".into(),
            ));
        }
        if self.key_namespace.len() > 1024 {
            return Err(RangeCacheError::Configuration(
                "range cache namespace must be at most 1024 bytes".into(),
            ));
        }

        match &self.disk_path {
            None => {
                if self.disk_capacity_bytes != 0
                    || self.block_size_bytes != 0
                    || self.write_buffer_bytes != 0
                {
                    return Err(RangeCacheError::Configuration(
                        "memory-only range cache must have zero disk capacity, block size, \
                         and write buffer"
                            .into(),
                    ));
                }
                if self.max_entry_bytes > self.ram_budget_bytes {
                    return Err(RangeCacheError::Configuration(format!(
                        "memory-only max entry {} exceeds RAM budget {}",
                        self.max_entry_bytes, self.ram_budget_bytes
                    )));
                }
            }
            Some(path) => {
                if path.as_os_str().is_empty() {
                    return Err(RangeCacheError::Configuration(
                        "NVMe cache path must not be empty".into(),
                    ));
                }
                if self.disk_capacity_bytes < PAGE_BYTES {
                    return Err(RangeCacheError::Configuration(format!(
                        "NVMe cache capacity must be at least {PAGE_BYTES} bytes"
                    )));
                }
                if self.block_size_bytes < PAGE_BYTES {
                    return Err(RangeCacheError::Configuration(format!(
                        "NVMe cache block size must be at least {PAGE_BYTES} bytes"
                    )));
                }
                let block_size = align_up(self.block_size_bytes, PAGE_BYTES)?;
                let minimum_device = block_size.checked_mul(8).ok_or_else(|| {
                    RangeCacheError::Configuration("NVMe block-size calculation overflow".into())
                })?;
                if self.disk_capacity_bytes < minimum_device {
                    return Err(RangeCacheError::Configuration(format!(
                        "NVMe cache capacity {} must hold at least eight blocks ({minimum_device})",
                        self.disk_capacity_bytes
                    )));
                }
                let serialized_ceiling = self
                    .max_entry_bytes
                    .checked_add(STORAGE_ENTRY_HEADROOM_BYTES)
                    .ok_or_else(|| {
                        RangeCacheError::Configuration(
                            "range cache max-entry calculation overflow".into(),
                        )
                    })?;
                if serialized_ceiling > block_size {
                    return Err(RangeCacheError::Configuration(format!(
                        "max entry {} plus serialization headroom exceeds NVMe block size \
                         {block_size}",
                        self.max_entry_bytes
                    )));
                }
                if self.device_min_entry_bytes < PAGE_BYTES
                    || !self.device_min_entry_bytes.is_multiple_of(PAGE_BYTES)
                {
                    return Err(RangeCacheError::Configuration(format!(
                        "NVMe minimum entry {} must be a non-zero multiple of {PAGE_BYTES}",
                        self.device_min_entry_bytes
                    )));
                }
                if self.write_buffer_bytes < PAGE_BYTES {
                    return Err(RangeCacheError::Configuration(format!(
                        "NVMe write buffer must be at least {PAGE_BYTES} bytes"
                    )));
                }
                if !self.write_buffer_bytes.is_multiple_of(PAGE_BYTES) {
                    return Err(RangeCacheError::Configuration(format!(
                        "NVMe write buffer must be aligned to {PAGE_BYTES}"
                    )));
                }
                let aggregate_write_buffers = self.write_buffer_reservation_bytes();
                let disk_index_estimate = self.disk_index_estimate_bytes();
                let reserved = aggregate_write_buffers
                    .checked_add(disk_index_estimate)
                    .ok_or_else(|| {
                        RangeCacheError::Configuration(
                            "NVMe cache RAM reservation overflows usize".into(),
                        )
                    })?;
                if reserved >= self.ram_budget_bytes {
                    return Err(RangeCacheError::Configuration(format!(
                        "Foyer's {FOYER_WRITE_BUFFER_COUNT} NVMe write buffers reserve \
                         {aggregate_write_buffers} bytes and its persistent index is estimated \
                         at {disk_index_estimate} bytes; their {reserved}-byte total must be \
                         smaller than the range-cache RAM budget {}",
                        self.ram_budget_bytes
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Errors are isolated from authoritative object-store data: callers may
/// discard/reopen the cache after any Foyer or local-I/O failure.
#[derive(Debug, Error)]
pub enum RangeCacheError {
    #[error("invalid immutable range cache configuration: {0}")]
    Configuration(String),

    #[error("invalid immutable range key: {0}")]
    InvalidKey(String),

    #[error(
        "range cache value length mismatch for {path} {start}..{end}: expected {expected}, \
         found {actual}"
    )]
    ValueLengthMismatch {
        path: String,
        start: u64,
        end: u64,
        expected: usize,
        actual: usize,
    },

    #[error("range cache directory {path} is already in use: {source}")]
    DirectoryBusy {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("range cache I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Foyer range cache error: {0}")]
    Foyer(#[from] foyer::Error),

    #[error("invalid authoritative range response: {0}")]
    ResponseValidation(String),

    #[error("authoritative range fetch failed: {0}")]
    Fetch(#[source] anyhow::Error),
}

impl RangeCacheError {
    /// Whether retrying directly against object storage is a safe bypass.
    ///
    /// Only failures owned by the reconstructible local cache qualify. An
    /// external Foyer error is the cache's wrapped read-through future (for
    /// example an S3 precondition failure) and must not be retried as though it
    /// were an NVMe fault: doing so can duplicate remote work and obscure an
    /// object-generation change.
    pub fn is_local_failure(&self) -> bool {
        match self {
            Self::DirectoryBusy { .. } | Self::Io(_) | Self::ValueLengthMismatch { .. } => true,
            Self::Foyer(error) => error.kind() != foyer::ErrorKind::External,
            Self::Configuration(_)
            | Self::InvalidKey(_)
            | Self::ResponseValidation(_)
            | Self::Fetch(_) => false,
        }
    }

    fn is_response_validation_failure(&self) -> bool {
        match self {
            Self::InvalidKey(_)
            | Self::ValueLengthMismatch { .. }
            | Self::ResponseValidation(_) => true,
            Self::Fetch(source) => source.downcast_ref::<RangeCacheError>().map_or_else(
                || source.downcast_ref::<object_store::Error>().is_none(),
                RangeCacheError::is_response_validation_failure,
            ),
            Self::Foyer(error) => error
                .downcast_ref::<RangeCacheError>()
                .is_some_and(RangeCacheError::is_response_validation_failure),
            Self::Configuration(_) | Self::DirectoryBusy { .. } | Self::Io(_) => false,
        }
    }
}

#[derive(Default)]
struct RangeCacheCounters {
    memory_hits: AtomicU64,
    disk_hits: AtomicU64,
    misses: AtomicU64,
    outer_fetches: AtomicU64,
    inserts: AtomicU64,
    admission_rejections: AtomicU64,
    corrupt_entries: AtomicU64,
    /// Bytes handed to the hybrid tier for the device: read-through misses
    /// and inserts of device-eligible keys.
    disk_eligible_bytes: AtomicU64,
    /// RAM hits of device-eligible keys served by a plain memory lookup,
    /// each one a device rewrite 3.5.4 enqueued.
    memory_first_hits: AtomicU64,
    /// Entries written to the device without a RAM copy (warm-up spans).
    disk_only_inserts: AtomicU64,
    /// Small reads served from a device span (no object-store request).
    small_read_span_hits: AtomicU64,
    /// Device spans fetched from the store to serve a small read.
    small_read_span_fetches: AtomicU64,
    /// Device extent lookups that found the extent (3.8).
    extent_hits: AtomicU64,
    /// Device extent lookups that did not.
    extent_misses: AtomicU64,
}

/// Stable counter snapshot for diagnostics and tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RangeCacheStats {
    pub memory_hits: u64,
    pub disk_hits: u64,
    pub misses: u64,
    pub outer_fetches: u64,
    pub inserts: u64,
    pub admission_rejections: u64,
    pub corrupt_entries: u64,
}

/// Synchronous, side-effect-free view of the process-wide range cache.
///
/// Observability surfaces use this instead of [`shared_range_cache`] so a
/// Prometheus scrape never initializes an NVMe device, acquires its directory
/// lock, or samples configuration before the first real range read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedRangeCacheSnapshot {
    pub ram_budget_bytes: usize,
    pub memory_capacity_bytes: usize,
    pub memory_usage_bytes: usize,
    pub write_buffer_reservation_bytes: usize,
    /// RAM reserved for the persistent index now.
    pub disk_index_estimate_bytes: usize,
    /// The index bound for a device full of its smallest entries (3.8).
    pub disk_index_full_estimate_bytes: usize,
    /// Entries the persistent index held at its last refresh (3.8).
    pub disk_index_entries: usize,
    pub disk_capacity_bytes: usize,
    pub disk_read_bytes: usize,
    pub disk_write_bytes: usize,
    pub stats: RangeCacheStats,
    pub device: DeviceTierStats,
}

/// Device-tier counters of a hybrid cache (all zero for a memory-only one).
///
/// Compare `disk_eligible_bytes` with the device's written bytes: writes well
/// below it mean entries were dropped before reaching the device (a full
/// submit queue or write buffer), writes well above it mean entries were
/// written more than once.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceTierStats {
    pub disk_eligible_bytes: u64,
    pub memory_first_hits: u64,
    pub disk_only_inserts: u64,
    /// Small reads served from a device span instead of the store (see
    /// [`DeviceTierOptions::small_read_spans`]).
    pub small_read_span_hits: u64,
    /// Device spans fetched from the store to serve a small read.
    pub small_read_span_fetches: u64,
    /// Device extent lookups that found the extent (see
    /// [`DeviceTierOptions::small_entry_extents`]).
    pub extent_hits: u64,
    /// Device extent lookups that did not find it.
    pub extent_misses: u64,
    /// Whether the device was opened with direct I/O.
    pub direct_io: bool,
}

/// Backing store for the range cache.
///
/// A memory-only cache is deliberately *not* a `HybridCache` with no device.
/// Foyer's hybrid cache starts background workers on whichever tokio runtime
/// first builds it, and this cache is reached through a process-global
/// `OnceCell`. Any host that creates and drops runtimes — every `#[tokio::test]`
/// does, and so does an embedded caller that opens a runtime per call — would
/// leave every later user awaiting workers that no longer exist. The pure
/// in-memory cache has no workers and therefore no runtime affinity, so the
/// default (RAM-only) tier is safe to share for the life of the process.
///
/// Every key reaches Foyer through one tier. Foyer joins concurrent callers
/// of a key into one in-flight fetch and runs the fetch a joiner brought
/// with the leader's context, whose type differs between the hybrid API and
/// its memory tier: a key reached through both panics when a hybrid lookup's
/// device probe misses while a memory read-through of the key waits on it.
/// A hybrid cache therefore routes each key by its length alone
/// ([`ImmutableRangeCache::memory_only`]), so lookups, read-throughs and
/// inserts of one key always use the same tier.
///
/// A hybrid cache opened with [`ImmutableRangeCache::open_deferred`] starts
/// as [`Self::Deferred`]: until its device has been recovered every lookup
/// misses and every read-through goes straight to the object store (no
/// Foyer call at all, so no key can reach two tiers), and then it serves
/// from the recovered cache.
#[derive(Clone)]
enum RangeCacheBackend {
    Memory(Cache<String, Bytes>),
    Hybrid(HybridCache<String, Bytes>),
    Deferred(Arc<DeferredBackend>),
}

/// The cache a deferred open is still building.
#[derive(Default)]
struct DeferredBackend {
    ready: std::sync::OnceLock<ImmutableRangeCache>,
    opened: tokio::sync::Notify,
}

impl RangeCacheBackend {
    /// The backend that serves now: a deferred one's recovered cache, or
    /// `None` while it is still opening.
    fn current(&self) -> Option<&RangeCacheBackend> {
        match self {
            Self::Deferred(deferred) => deferred.ready.get().map(|cache| &cache.cache),
            backend => Some(backend),
        }
    }

    fn usage(&self) -> usize {
        match self.current() {
            Some(Self::Memory(cache)) => cache.usage(),
            Some(Self::Hybrid(cache)) => cache.memory().usage(),
            _ => 0,
        }
    }

    fn evict_all(&self) {
        match self.current() {
            Some(Self::Memory(cache)) => cache.evict_all(),
            Some(Self::Hybrid(cache)) => cache.memory().evict_all(),
            _ => {}
        }
    }

    /// Resize the RAM tier (3.8, elastic cache budget). Foyer evicts down
    /// to the new capacity synchronously, so callers keep this off the
    /// request path.
    fn resize_memory(&self, capacity: usize) -> Result<(), String> {
        match self.current() {
            Some(Self::Memory(cache)) => cache.resize(capacity.max(1)).map_err(|e| e.to_string()),
            Some(Self::Hybrid(cache)) => cache
                .memory()
                .resize(capacity.max(1))
                .map_err(|e| e.to_string()),
            _ => Ok(()),
        }
    }

    fn disk_read_bytes(&self) -> usize {
        match self.current() {
            Some(Self::Hybrid(cache)) => cache.statistics().disk_read_bytes(),
            _ => 0,
        }
    }

    fn disk_write_bytes(&self) -> usize {
        match self.current() {
            Some(Self::Hybrid(cache)) => cache.statistics().disk_write_bytes(),
            _ => 0,
        }
    }

    /// `memory_only` keeps a hybrid cache's entry off its device.
    fn insert(&self, key: String, value: Bytes, memory_only: bool) {
        match self {
            Self::Deferred(_) => {
                if let Some(backend) = self.current() {
                    backend.insert(key, value, memory_only);
                }
            }
            Self::Memory(cache) => {
                cache.insert(key, value);
            }
            Self::Hybrid(cache) if memory_only => {
                cache.memory().insert(key, value);
            }
            Self::Hybrid(cache) => {
                cache.insert(key, value);
            }
        }
    }

    /// Write `value` to a hybrid cache's device without keeping it in its
    /// memory tier. `false` for a memory-only cache or when admission
    /// refuses it.
    fn insert_disk_only(&self, key: String, value: Bytes) -> bool {
        match self.current() {
            Some(Self::Hybrid(cache)) => cache.storage_writer(key).insert(value).is_some(),
            _ => false,
        }
    }

    /// Look up a device-eligible key without admitting what the device
    /// returns to the memory tier (3.8 extents): a plain memory lookup
    /// (no in-flight fetch is joined), then the device itself. A hybrid
    /// `get` inserts a device hit into the memory tier, which for an extent
    /// read on behalf of one small entry evicted resident small entries to
    /// make room for bytes that were dropped again right after.
    async fn get_device(&self, key: &str) -> Result<Option<(Bytes, Source)>, RangeCacheError> {
        let Some(Self::Hybrid(cache)) = self.current() else {
            return Ok(None);
        };
        if let Some(entry) = cache.memory().get(key) {
            return Ok(Some((entry.value().clone(), Source::Memory)));
        }
        Ok(match cache.storage().load(key).await? {
            foyer::Load::Entry { value, .. } => Some((value, Source::Disk)),
            foyer::Load::Piece { piece, .. } => Some((piece.value().clone(), Source::Disk)),
            _ => None,
        })
    }

    /// Drop the RAM copy of a hybrid cache's entry, keeping its device copy.
    fn evict_memory(&self, key: &str) {
        if let Some(Self::Hybrid(cache)) = self.current() {
            cache.memory().remove(key);
        }
    }

    fn remove(&self, key: &str) {
        match self.current() {
            Some(Self::Memory(cache)) => {
                cache.remove(key);
            }
            Some(Self::Hybrid(cache)) => cache.remove(key),
            _ => {}
        }
    }

    /// Look up a resident value and where it came from. `memory_only`
    /// keeps a hybrid cache's lookup in its memory tier, where such a key
    /// lives, so it never joins a memory read-through of the same key.
    async fn get(
        &self,
        key: &str,
        memory_only: bool,
    ) -> Result<Option<(Bytes, Source)>, RangeCacheError> {
        match self {
            Self::Deferred(_) => match self.current() {
                Some(backend) => Box::pin(backend.get(key, memory_only)).await,
                None => Ok(None),
            },
            Self::Memory(cache) => Ok(cache
                .get(key)
                .map(|entry| (entry.value().clone(), entry.source()))),
            Self::Hybrid(cache) if memory_only => Ok(cache
                .memory()
                .get(key)
                .map(|entry| (entry.value().clone(), entry.source()))),
            Self::Hybrid(cache) => Ok(cache
                .get(key)
                .await?
                .map(|entry| (entry.value().clone(), entry.source()))),
        }
    }

    /// Single-flight read-through. Both backends deduplicate concurrent
    /// fetches of the same cold key, so the caller's fetch runs at most once.
    async fn get_or_fetch<F, FU>(
        &self,
        key: &str,
        fetch: F,
        memory_only: bool,
        memory_first: bool,
    ) -> Result<(Bytes, Source), RangeCacheError>
    where
        F: FnOnce() -> FU,
        FU: Future<Output = Result<Bytes, anyhow::Error>> + Send + 'static,
    {
        match self {
            Self::Deferred(_) => match self.current() {
                Some(backend) => {
                    Box::pin(backend.get_or_fetch(key, fetch, memory_only, memory_first)).await
                }
                // Still opening: the authoritative read, uncached.
                None => {
                    let value = fetch().await.map_err(RangeCacheError::Fetch)?;
                    Ok((value, Source::Outer))
                }
            },
            Self::Memory(cache) => {
                let entry = cache.get_or_fetch(key, fetch).await?;
                Ok((entry.value().clone(), entry.source()))
            }
            Self::Hybrid(cache) if memory_only => {
                let entry = cache.memory().get_or_fetch(key, fetch).await?;
                Ok((entry.value().clone(), entry.source()))
            }
            Self::Hybrid(cache) => {
                // A plain memory lookup joins no in-flight fetch, so it can
                // never mix fetch contexts with a read-through of this key;
                // a resident value is returned without being enqueued for
                // the device again (see `DeviceTierOptions::memory_first_hits`).
                // A key inserted between this lookup and the read-through
                // below is still rewritten once.
                if memory_first {
                    if let Some(entry) = cache.memory().get(key) {
                        return Ok((entry.value().clone(), Source::Memory));
                    }
                }
                let entry = cache.get_or_fetch(key, fetch).await?;
                Ok((entry.value().clone(), entry.source()))
            }
        }
    }

    async fn destroy_storage(&self) -> Result<(), RangeCacheError> {
        match self {
            Self::Deferred(_) => match self.current() {
                Some(backend) => Box::pin(backend.destroy_storage()).await,
                None => Ok(()),
            },
            // Nothing is persisted, so `clear_memory` already emptied it.
            Self::Memory(_) => Ok(()),
            Self::Hybrid(cache) => {
                cache.storage().destroy().await?;
                Ok(())
            }
        }
    }

    async fn close(&self) -> Result<(), RangeCacheError> {
        match self {
            Self::Deferred(_) => match self.current() {
                Some(backend) => Box::pin(backend.close()).await,
                None => Ok(()),
            },
            Self::Memory(_) => Ok(()),
            Self::Hybrid(cache) => {
                cache.close().await?;
                Ok(())
            }
        }
    }
}

/// RAM reserved for a hybrid cache's persistent index and the RAM tier
/// that leaves (3.8, [`DeviceTierOptions::index_reservation_by_use`]).
#[derive(Debug, Default)]
struct IndexReservation {
    /// Bytes reserved for the persistent index now.
    reserved: AtomicUsize,
    /// Capacity of the RAM tier now; the tier's admission filter reads it.
    memory_capacity: Arc<AtomicUsize>,
    /// Entries Foyer's index held at the last refresh.
    entries: AtomicUsize,
    /// Estimated heap bytes of Foyer's index at the last refresh.
    heap_bytes: AtomicUsize,
    /// Times the RAM tier was resized to follow the index.
    resizes: AtomicU64,
    last_refresh_ms: AtomicU64,
    resizing: std::sync::Mutex<()>,
    /// RAM budget in effect when the elastic cache budget (3.8,
    /// [`crate::cache_governor`]) moved it away from the configured one;
    /// `0` = the configured budget.
    elastic_budget: AtomicUsize,
}

impl IndexReservation {
    fn new(reserved: usize, memory_capacity: Arc<AtomicUsize>) -> Self {
        Self {
            reserved: AtomicUsize::new(reserved),
            memory_capacity,
            ..Self::default()
        }
    }
}

/// Milliseconds since the first call (a monotonic clock for rate limits).
fn monotonic_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// Cloneable process cache for immutable object-store ranges.
#[derive(Clone)]
pub struct ImmutableRangeCache {
    cache: RangeCacheBackend,
    config: Arc<RangeCacheConfig>,
    counters: Arc<RangeCacheCounters>,
    /// The persistent-index reservation and the RAM tier it leaves.
    index: Arc<IndexReservation>,
    /// The device was opened with direct I/O (see [`DirectIoMode`]).
    direct_io: bool,
    /// This cache's small-read span GETs in flight ([`SpanFlights`]).
    span_flights: SpanFlights,
    // Holding the file keeps the cache directory process-exclusive. Foyer's
    // filesystem device does not lock the directory itself.
    _directory_lock: Option<Arc<File>>,
}

impl fmt::Debug for ImmutableRangeCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImmutableRangeCache")
            .field("ram_budget_bytes", &self.config.ram_budget_bytes)
            .field("memory_capacity_bytes", &self.memory_capacity_bytes())
            .field("memory_usage_bytes", &self.memory_usage_bytes())
            .field("disk_path", &self.config.disk_path)
            .field("disk_capacity_bytes", &self.config.disk_capacity_bytes)
            .field("max_entry_bytes", &self.config.max_entry_bytes)
            .field("hybrid", &self.is_hybrid())
            .field("stats", &self.stats())
            .finish()
    }
}

impl ImmutableRangeCache {
    /// Open a memory-only or persistent hybrid cache.
    pub async fn open(mut config: RangeCacheConfig) -> Result<Self, RangeCacheError> {
        config.validate()?;
        if config.disk_path.is_some() {
            config.block_size_bytes = align_up(config.block_size_bytes, PAGE_BYTES)?;
            config.disk_capacity_bytes = align_down(config.disk_capacity_bytes, PAGE_BYTES);
            fit_block_files_to_fd_limit(&mut config, open_file_limit())?;
        }

        // The smallest RAM tier this cache runs with: everything but the
        // write buffers and the full-device index bound. With by-use index
        // sizing the tier is grown right after the device is recovered
        // (`refresh_index_reservation`), so shards are sized for the
        // smallest tier.
        let memory_capacity = config.memory_capacity_bytes();
        let logical_memory_capacity = Arc::new(AtomicUsize::new(memory_capacity));
        let index = Arc::new(IndexReservation::new(
            config.disk_index_estimate_bytes(),
            logical_memory_capacity.clone(),
        ));
        let max_entry_bytes = config.max_entry_bytes;
        // Foyer divides the capacity evenly between shards. Keep every shard
        // large enough for the heaviest admissible resident entry; otherwise
        // a valid page in a small cache would be inserted and immediately
        // evicted merely because its shard is smaller than the page.
        let maximum_resident_weight = max_entry_bytes
            .saturating_add(STORAGE_KEY_BYTES)
            .min(memory_capacity)
            .max(1);
        let memory_shards =
            (memory_capacity / maximum_resident_weight).clamp(1, config.memory_shards.max(1));
        // The policy is chosen once, for the store and the tier the cache
        // opens with.
        config.eviction = config.eviction.resolve(memory_capacity, config.store);
        let weighter = |key: &String, value: &Bytes| key.len().saturating_add(value.len());
        let admits = move |key: &String, value: &Bytes| {
            let weight = key.len().saturating_add(value.len());
            let capacity = logical_memory_capacity.load(Ordering::Relaxed);
            capacity > 0 && value.len() <= max_entry_bytes && weight <= capacity
        };

        // No disk tier means no Foyer storage engine, and therefore no
        // background workers bound to the calling runtime. See
        // `RangeCacheBackend` for why that distinction has to be structural
        // rather than a hybrid cache configured with an empty device.
        let Some(disk_path) = config.disk_path.clone() else {
            let cache = CacheBuilder::new(memory_capacity.max(1))
                .with_shards(memory_shards)
                .with_eviction_config(config.eviction.config())
                .with_weighter(weighter)
                .with_filter(admits)
                .build();
            tracing::info!(
                range_cache_ram_budget_bytes = config.ram_budget_bytes,
                range_cache_memory_bytes = config.memory_capacity_bytes(),
                range_cache_max_entry_bytes = config.max_entry_bytes,
                range_cache_shards = memory_shards,
                range_cache_eviction = config.eviction.as_str(),
                range_cache_store = config.store.as_str(),
                range_cache_hybrid = false,
                "opened immutable object-range cache"
            );
            return Ok(Self {
                cache: RangeCacheBackend::Memory(cache),
                config: Arc::new(config),
                counters: Arc::new(RangeCacheCounters::default()),
                index,
                direct_io: false,
                span_flights: SpanFlights::default(),
                _directory_lock: None,
            });
        };

        let mut builder = HybridCacheBuilder::new()
            .with_name("namidb-range-cache")
            .with_policy(HybridCachePolicy::WriteOnInsertion)
            .with_flush_on_close(true)
            .memory(memory_capacity.max(1))
            .with_shards(memory_shards)
            .with_eviction_config(config.eviction.config())
            .with_weighter(weighter)
            .with_filter(admits)
            .storage();

        let (directory_lock, direct_io) = {
            let path = disk_path.as_path();
            std::fs::create_dir_all(path)?;
            let lock = lock_cache_directory(path)?;
            prepare_block_files(path, config.block_size_bytes, config.disk_capacity_bytes)?;
            if config.device.preallocate {
                config.disk_capacity_bytes = reserve_block_files(
                    path,
                    config.block_size_bytes,
                    config.disk_capacity_bytes,
                    reserve_file_space,
                )?;
            }
            let direct_io =
                resolve_direct_io(path, config.device.direct_io, open_block_file_direct)?;
            let device = FsDeviceBuilder::new(path).with_capacity(config.disk_capacity_bytes);
            #[cfg(target_os = "linux")]
            let device = device.with_direct(direct_io);
            let device = device.build()?;
            let engine = BlockEngineConfig::new(device)
                .with_block_size(config.block_size_bytes)
                .with_indexer_shards(FOYER_INDEXER_SHARDS)
                .with_recover_concurrency(config.device.recover_concurrency.max(1))
                .with_flushers(1)
                .with_reclaimers(1)
                .with_buffer_pool_size(config.write_buffer_bytes)
                .with_submit_queue_size_threshold(config.submit_queue_threshold_bytes())
                // No tombstone log: opening one reads it a page at a time,
                // which took 1.4 s for an 8 GiB device before the first
                // query after a start could use the cache. Keys name
                // immutable generations, so the only removals are of entries
                // that failed validation; one that reappears after a restart
                // fails validation again and is removed again.
                .with_tombstone_log(false);
            builder = builder
                .with_recover_mode(RecoverMode::Quiet)
                .with_engine_config(engine);
            (Some(Arc::new(lock)), direct_io)
        };

        let cache = RangeCacheBackend::Hybrid(builder.build().await?);
        tracing::info!(
            range_cache_ram_budget_bytes = config.ram_budget_bytes,
            range_cache_memory_bytes = config.memory_capacity_bytes(),
            range_cache_write_buffer_bytes = config.write_buffer_reservation_bytes(),
            range_cache_disk_index_estimate_bytes = config.disk_index_estimate_bytes(),
            range_cache_disk_bytes = config.disk_capacity_bytes,
            range_cache_max_entry_bytes = config.max_entry_bytes,
            range_cache_shards = memory_shards,
            range_cache_eviction = config.eviction.as_str(),
            range_cache_store = config.store.as_str(),
            range_cache_hybrid = config.is_hybrid(),
            range_cache_direct_io = direct_io,
            "opened immutable object-range cache"
        );
        let opened = Self {
            cache,
            config: Arc::new(config),
            counters: Arc::new(RangeCacheCounters::default()),
            index,
            direct_io,
            span_flights: SpanFlights::default(),
            _directory_lock: directory_lock,
        };
        // The device is recovered: size the index reservation by what it
        // holds now.
        opened.refresh_index_reservation(true);
        Ok(opened)
    }

    /// The cache that serves: a deferred open's recovered cache once it is
    /// ready, this one otherwise.
    fn served(&self) -> &ImmutableRangeCache {
        match &self.cache {
            RangeCacheBackend::Deferred(deferred) => deferred.ready.get().unwrap_or(self),
            _ => self,
        }
    }

    /// Size the persistent-index reservation by what Foyer's index holds
    /// now and resize the RAM tier to what it leaves (3.8,
    /// [`DeviceTierOptions::index_reservation_by_use`]). At most once per
    /// [`INDEX_RESERVATION_REFRESH_MS`] unless `force`. The reservation
    /// grows once the index has used half of its headroom and shrinks when
    /// it is a whole headroom (or a 64th of the budget) above what is
    /// needed, so the tier is not resized on every refresh.
    fn refresh_index_reservation(&self, force: bool) {
        let cache = self.served();
        let config = cache.config.as_ref();
        if !config.device.index_reservation_by_use {
            return;
        }
        let RangeCacheBackend::Hybrid(hybrid) = &cache.cache else {
            return;
        };
        let state = &cache.index;
        let now = monotonic_ms();
        if force {
            state.last_refresh_ms.store(now, Ordering::Relaxed);
        } else {
            let last = state.last_refresh_ms.load(Ordering::Relaxed);
            if now.saturating_sub(last) < INDEX_RESERVATION_REFRESH_MS
                || state
                    .last_refresh_ms
                    .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                    .is_err()
            {
                return;
            }
        }
        let Some(usage) = hybrid.storage().index_usage() else {
            return;
        };
        state.entries.store(usage.entries, Ordering::Relaxed);
        state.heap_bytes.store(usage.heap_bytes, Ordering::Relaxed);
        let Ok(_resizing) = state.resizing.try_lock() else {
            return;
        };
        let target = config.index_reservation_for(usage.entries, usage.heap_bytes);
        let current = state.reserved.load(Ordering::Relaxed);
        let headroom = config.index_reservation_headroom_bytes;
        let step = headroom.max(config.ram_budget_bytes / 64);
        let grow = target > current
            && (target == config.disk_index_estimate_bytes() || target - headroom / 2 > current);
        let shrink = target.saturating_add(step) < current;
        if !(force || grow || shrink) || target == current {
            return;
        }
        let capacity = cache.memory_capacity_for(target);
        if let Err(error) = hybrid.memory().resize(capacity.max(1)) {
            tracing::warn!(%error, capacity, "range cache RAM tier was not resized");
            return;
        }
        state.reserved.store(target, Ordering::Relaxed);
        state.memory_capacity.store(capacity, Ordering::Relaxed);
        state.resizes.fetch_add(1, Ordering::Relaxed);
        tracing::info!(
            index_entries = usage.entries,
            index_heap_bytes = usage.heap_bytes,
            index_reserved_bytes = target,
            index_full_estimate_bytes = config.disk_index_estimate_bytes(),
            range_cache_memory_bytes = capacity,
            "range cache RAM tier resized to follow the NVMe index"
        );
    }

    /// The RAM budget in effect (3.8): the configured one, or the one the
    /// elastic cache budget ([`crate::cache_governor`]) set.
    pub fn ram_budget_now_bytes(&self) -> usize {
        let cache = self.served();
        match cache.index.elastic_budget.load(Ordering::Relaxed) {
            0 => cache.config.ram_budget_bytes,
            bytes => bytes,
        }
    }

    /// RAM pages left by the budget in effect when `index_reserved` bytes
    /// are reserved for the persistent index next to both write buffers.
    fn memory_capacity_for(&self, index_reserved: usize) -> usize {
        self.ram_budget_now_bytes()
            .saturating_sub(self.config.write_buffer_reservation_bytes())
            .saturating_sub(index_reserved)
    }

    /// Move the RAM budget to `bytes` (3.8, the elastic cache budget): the
    /// RAM tier is resized to what the new budget leaves after the write
    /// buffers and the persistent-index reservation in effect, through the
    /// same lock and capacity word as the index reservation's resizes.
    /// Foyer evicts down synchronously, so this runs on the cache
    /// governor's thread, never on a read. Returns whether the tier was
    /// resized (false while a deferred open is still recovering, or when
    /// the budget is already in effect).
    pub fn set_ram_budget(&self, bytes: usize) -> bool {
        let cache = self.served();
        if cache.cache.current().is_none() {
            return false;
        }
        let state = &cache.index;
        let _resizing = state
            .resizing
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let stored = if bytes == cache.config.ram_budget_bytes {
            0
        } else {
            bytes.max(1)
        };
        if state.elastic_budget.swap(stored, Ordering::Relaxed) == stored {
            return false;
        }
        let capacity = cache.memory_capacity_for(state.reserved.load(Ordering::Relaxed));
        if let Err(error) = cache.cache.resize_memory(capacity) {
            tracing::warn!(%error, capacity, "range cache RAM tier was not resized");
            return false;
        }
        state.memory_capacity.store(capacity, Ordering::Relaxed);
        state.resizes.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Evict about `bytes` from the RAM tier (3.8, partial reclaim under
    /// memory pressure) by resizing it below what it holds and back.
    /// Returns the bytes it released. The device keeps its entries.
    pub fn shed_memory(&self, bytes: usize) -> usize {
        let cache = self.served();
        if cache.cache.current().is_none() || bytes == 0 {
            return 0;
        }
        let state = &cache.index;
        let _resizing = state
            .resizing
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = cache.cache.usage();
        let capacity = state.memory_capacity.load(Ordering::Relaxed);
        if before == 0 {
            return 0;
        }
        if let Err(error) = cache.cache.resize_memory(before.saturating_sub(bytes)) {
            tracing::warn!(%error, "range cache RAM tier was not shed");
        }
        if let Err(error) = cache.cache.resize_memory(capacity) {
            tracing::warn!(%error, capacity, "range cache RAM tier was not restored after a shed");
        }
        before.saturating_sub(cache.cache.usage())
    }

    /// The configuration in effect: for a deferred open, the opened cache's
    /// once it is ready (its device may have been lowered to the disk space
    /// there was, or have fallen back to RAM), the requested one before.
    pub fn config(&self) -> &RangeCacheConfig {
        match &self.cache {
            RangeCacheBackend::Deferred(deferred) => deferred
                .ready
                .get()
                .map_or(self.config.as_ref(), ImmutableRangeCache::config),
            _ => &self.config,
        }
    }

    /// Whether the device was opened with direct I/O (false without one,
    /// and while a deferred open is still recovering it).
    pub fn direct_io(&self) -> bool {
        match &self.cache {
            RangeCacheBackend::Deferred(deferred) => deferred
                .ready
                .get()
                .is_some_and(ImmutableRangeCache::direct_io),
            _ => self.direct_io,
        }
    }

    /// Whether the cache serves lookups: false while a deferred open is
    /// still recovering its device.
    pub fn is_ready(&self) -> bool {
        self.cache.current().is_some()
    }

    /// Wait until a deferred open has finished (at once for any other).
    pub async fn ready(&self) {
        if let RangeCacheBackend::Deferred(deferred) = &self.cache {
            loop {
                let opened = deferred.opened.notified();
                if deferred.ready.get().is_some() {
                    return;
                }
                opened.await;
            }
        }
    }

    /// Open a hybrid cache whose device is recovered in the background.
    ///
    /// Recovery reads one blob index per flushed write buffer, which takes
    /// seconds to minutes on a multi-terabyte device; [`Self::open`] makes
    /// every reader wait for it. The cache returned here is usable at once:
    /// until recovery ends it caches nothing and every read goes to the
    /// object store, then it serves from the recovered device. A device that
    /// fails to open leaves a RAM-only cache of the same RAM tier
    /// (`on_failure` is told, for the degraded flag). Must be called inside a
    /// tokio runtime that outlives the cache: Foyer's workers run on it.
    pub fn open_deferred(
        mut config: RangeCacheConfig,
        on_failure: fn(&RangeCacheError),
    ) -> Result<Self, RangeCacheError> {
        config.validate()?;
        if !config.is_hybrid() {
            return Err(RangeCacheError::Configuration(
                "a deferred open needs an NVMe device".into(),
            ));
        }
        config.block_size_bytes = align_up(config.block_size_bytes, PAGE_BYTES)?;
        config.disk_capacity_bytes = align_down(config.disk_capacity_bytes, PAGE_BYTES);
        fit_block_files_to_fd_limit(&mut config, open_file_limit())?;
        config.validate()?;
        let deferred = Arc::new(DeferredBackend::default());
        let cache = Self {
            cache: RangeCacheBackend::Deferred(deferred.clone()),
            config: Arc::new(config.clone()),
            counters: Arc::new(RangeCacheCounters::default()),
            index: Arc::new(IndexReservation::new(
                config.disk_index_estimate_bytes(),
                Arc::new(AtomicUsize::new(config.memory_capacity_bytes())),
            )),
            direct_io: false,
            span_flights: SpanFlights::default(),
            _directory_lock: None,
        };
        // A device that does not open leaves its whole RAM budget to the
        // RAM-only fallback, as a failed synchronous open does
        // ([`open_or_degrade`]): no write buffers or index to reserve.
        let memory_capacity = config.ram_budget_bytes;
        let namespace = config.key_namespace.clone();
        tokio::spawn(async move {
            #[cfg(test)]
            deferred_open_hold().await;
            let started = std::time::Instant::now();
            let opened = match Self::open(config).await {
                Ok(opened) => {
                    tracing::info!(
                        recover_ms = started.elapsed().as_millis() as u64,
                        "NVMe range cache recovered; serving from it"
                    );
                    opened
                }
                Err(error) => {
                    tracing::error!(
                        %error,
                        memory_capacity,
                        "range cache device did not open; serving it from RAM only"
                    );
                    on_failure(&error);
                    let mut fallback = RangeCacheConfig::memory_only(memory_capacity.max(1));
                    fallback.key_namespace = namespace;
                    match Self::open(fallback).await {
                        Ok(fallback) => fallback,
                        Err(error) => {
                            tracing::error!(%error, "RAM-only range cache did not open either");
                            return;
                        }
                    }
                }
            };
            let _ = deferred.ready.set(opened);
            deferred.opened.notify_waiters();
        });
        Ok(cache)
    }

    pub fn is_hybrid(&self) -> bool {
        // Foyer 0.22.3's `HybridCache::is_hybrid()` misidentifies its noop
        // storage engine as enabled because its `TypeId` check observes the
        // erased Arc. Our validated configuration is the authoritative mode.
        self.config().is_hybrid()
    }

    pub fn ram_budget_bytes(&self) -> usize {
        self.config().ram_budget_bytes
    }

    /// Capacity of the RAM tier now: the budget less both write buffers and
    /// the persistent-index reservation in effect.
    pub fn memory_capacity_bytes(&self) -> usize {
        self.served().index.memory_capacity.load(Ordering::Relaxed)
    }

    pub fn memory_usage_bytes(&self) -> usize {
        self.cache.usage()
    }

    pub fn write_buffer_reservation_bytes(&self) -> usize {
        self.config().write_buffer_reservation_bytes()
    }

    /// RAM reserved for the persistent index now (with by-use sizing, what
    /// the index holds plus margin and headroom; otherwise the full-device
    /// bound).
    pub fn disk_index_estimate_bytes(&self) -> usize {
        self.served().index.reserved.load(Ordering::Relaxed)
    }

    /// The persistent index's bound for a device full of its smallest
    /// entries: the most [`Self::disk_index_estimate_bytes`] can reach.
    pub fn disk_index_full_estimate_bytes(&self) -> usize {
        self.config().disk_index_estimate_bytes()
    }

    /// Entries Foyer's persistent index held at the last refresh and its
    /// estimated heap bytes (zero without by-use sizing).
    pub fn disk_index_usage(&self) -> (usize, usize) {
        let index = &self.served().index;
        (
            index.entries.load(Ordering::Relaxed),
            index.heap_bytes.load(Ordering::Relaxed),
        )
    }

    pub fn disk_capacity_bytes(&self) -> usize {
        self.config().disk_capacity_bytes
    }

    pub fn disk_read_bytes(&self) -> usize {
        self.cache.disk_read_bytes()
    }

    pub fn disk_write_bytes(&self) -> usize {
        self.cache.disk_write_bytes()
    }

    /// Reclaim only the RAM tier while preserving persistent NVMe pages.
    ///
    /// `evict_all` is intentional: Foyer 0.22's bulk `clear` drops entries but
    /// leaves its shard usage counter stale, whereas eviction decrements both
    /// resident bytes and accounting. Write-on-insertion mode has no eviction
    /// pipe, so already-persisted pages are not redundantly rewritten.
    pub fn clear_memory(&self) {
        self.cache.evict_all();
    }

    /// Device-tier counters (see [`DeviceTierStats`]).
    pub fn device_stats(&self) -> DeviceTierStats {
        DeviceTierStats {
            disk_eligible_bytes: self.counters.disk_eligible_bytes.load(Ordering::Relaxed),
            memory_first_hits: self.counters.memory_first_hits.load(Ordering::Relaxed),
            disk_only_inserts: self.counters.disk_only_inserts.load(Ordering::Relaxed),
            small_read_span_hits: self.counters.small_read_span_hits.load(Ordering::Relaxed),
            small_read_span_fetches: self
                .counters
                .small_read_span_fetches
                .load(Ordering::Relaxed),
            extent_hits: self.counters.extent_hits.load(Ordering::Relaxed),
            extent_misses: self.counters.extent_misses.load(Ordering::Relaxed),
            direct_io: self.direct_io(),
        }
    }

    pub fn stats(&self) -> RangeCacheStats {
        RangeCacheStats {
            memory_hits: self.counters.memory_hits.load(Ordering::Relaxed),
            disk_hits: self.counters.disk_hits.load(Ordering::Relaxed),
            misses: self.counters.misses.load(Ordering::Relaxed),
            outer_fetches: self.counters.outer_fetches.load(Ordering::Relaxed),
            inserts: self.counters.inserts.load(Ordering::Relaxed),
            admission_rejections: self.counters.admission_rejections.load(Ordering::Relaxed),
            corrupt_entries: self.counters.corrupt_entries.load(Ordering::Relaxed),
        }
    }

    /// Read an exact byte range from an object pinned by metadata obtained
    /// from HEAD/list. Arbitrary requests are normalized into fixed aligned
    /// pages, so overlapping callers coalesce onto identical Foyer
    /// single-flight keys.
    pub async fn read_meta_range(
        &self,
        store: Arc<dyn ObjectStore>,
        meta: &ObjectMeta,
        range: Range<u64>,
    ) -> Result<Bytes, RangeCacheError> {
        let generation = PinnedObjectGeneration::from_meta(meta)?;
        self.read_object_range(store, &meta.location, &generation, meta.size, range)
            .await
    }

    /// Read an exact object range with an explicit generation precondition.
    ///
    /// `object_size` must come from the same pinned metadata snapshot. The
    /// method issues only page-aligned `GetOptions` range reads and sets either
    /// `version` or `If-Match` on every miss. Up to sixteen independent pages
    /// are fetched concurrently; requests for the same page share Foyer's
    /// single-flight future.
    pub async fn read_object_range(
        &self,
        store: Arc<dyn ObjectStore>,
        location: &ObjectPath,
        generation: &PinnedObjectGeneration,
        object_size: u64,
        range: Range<u64>,
    ) -> Result<Bytes, RangeCacheError> {
        self.read_object_range_limited(
            store,
            location,
            generation,
            object_size,
            range,
            None,
            None,
            ReadGranularity::Pages,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn read_object_range_limited(
        &self,
        store: Arc<dyn ObjectStore>,
        location: &ObjectPath,
        generation: &PinnedObjectGeneration,
        object_size: u64,
        range: Range<u64>,
        remote_limit: Option<Arc<Semaphore>>,
        source_counters: Option<Arc<PinnedObjectRangeCounters>>,
        granularity: ReadGranularity,
    ) -> Result<Bytes, RangeCacheError> {
        let gate_kind = match granularity {
            ReadGranularity::Pages => crate::statement_waits::WaitKind::ObjectRangeGate,
            ReadGranularity::Block | ReadGranularity::Fine => {
                crate::statement_waits::WaitKind::ObjectSmallGate
            }
        };
        if range.start > range.end || range.end > object_size {
            return Err(RangeCacheError::InvalidKey(format!(
                "requested range {}..{} is outside object {} of size {object_size}",
                range.start, range.end, location
            )));
        }
        if range.is_empty() {
            return Ok(Bytes::new());
        }
        let requested_len = usize::try_from(range.end - range.start).map_err(|_| {
            RangeCacheError::InvalidKey(format!(
                "requested range length {} does not fit this platform",
                range.end - range.start
            ))
        })?;
        let configured_page = u64::try_from(self.config.page_size_bytes).map_err(|_| {
            RangeCacheError::Configuration(
                "configured range-cache page size does not fit u64".into(),
            )
        })?;
        let block_len = range.end - range.start;
        let page_size = match granularity {
            ReadGranularity::Block if block_len <= MAX_BLOCK_READ_BYTES => block_len,
            ReadGranularity::Fine => FINE_RANGE_PAGE_BYTES.min(configured_page),
            _ => configured_page,
        };
        // A block is its own page, whatever its alignment.
        let first_page = if page_size == block_len && granularity == ReadGranularity::Block {
            range.start
        } else {
            range.start / page_size * page_size
        };
        let path_string = location.to_string();
        // Scope every key to the store. Backend generations are only unique
        // within one store: two buckets can hold different objects at one
        // path with colliding tokens. See `cache_store_token` for why the
        // scope is the store's identity rather than the process's instance.
        let store_token = cache_store_token(&store);
        let generation_token = format!("{}@{store_token}", generation.cache_token()?);
        let step = usize::try_from(page_size).map_err(|_| {
            RangeCacheError::Configuration("range-cache page size does not fit usize".into())
        })?;
        let pages = (first_page..range.end)
            .step_by(step)
            .map(|start| start..start.saturating_add(page_size).min(object_size));

        let fetched: Vec<(Range<u64>, Bytes)> = stream::iter(pages)
            .map(|page| {
                let cache = self.clone();
                let store = store.clone();
                let location = location.clone();
                let path_string = path_string.clone();
                let generation = generation.clone();
                let generation_token = generation_token.clone();
                let remote_limit = remote_limit.clone();
                let source_counters = source_counters.clone();
                async move {
                    let fetch_page = page.clone();
                    let origin = fetch_origin();
                    let fetch_origin = origin.clone();
                    // A page too small for the device is backed by the
                    // device-sized span around it (see
                    // `DeviceTierOptions::small_read_spans`).
                    let span_backing = cache.small_read_spans(&page, object_size).map(|spans| {
                        (
                            cache.clone(),
                            spans,
                            path_string.clone(),
                            generation_token.clone(),
                        )
                    });
                    let value = cache
                        .get_or_fetch_traced(
                            &path_string,
                            &generation_token,
                            page.clone(),
                            origin,
                            move || async move {
                                if let Some((span_cache, spans, path, token)) = span_backing {
                                    if let Some((bytes, from)) = span_cache
                                        .small_read_from_spans(
                                            SpanRead {
                                                store: store.clone(),
                                                location: location.clone(),
                                                generation: generation.clone(),
                                                object_size,
                                                span: spans.0.clone(),
                                                path,
                                                token,
                                                remote_limit: remote_limit.clone(),
                                                gate_kind,
                                                counters: source_counters.clone(),
                                            },
                                            spans,
                                            &fetch_page,
                                        )
                                        .await
                                    {
                                        fetch_origin.store(from, Ordering::Release);
                                        return Ok(bytes);
                                    }
                                }
                                // 3.6 r4-uniq: an object this process just
                                // uploaded is read back from its body.
                                if let Some(bytes) = crate::fresh_objects::read(
                                    &store,
                                    &location,
                                    &generation,
                                    object_size,
                                    &fetch_page,
                                ) {
                                    return Ok(bytes);
                                }
                                let _permit = match remote_limit {
                                    Some(limit) => Some(
                                        crate::statement_waits::acquire_gate_owned(
                                            limit, gate_kind,
                                        )
                                        .await
                                        .expect("pinned range semaphore is never closed"),
                                    ),
                                    None => None,
                                };
                                // Count only requests that progress past the concurrency gate.
                                // A cancelled future waiting for a permit never reaches the
                                // authoritative store and must not inflate remote I/O metrics.
                                if let Some(counters) = source_counters.as_ref() {
                                    counters.remote_requests.fetch_add(1, Ordering::Relaxed);
                                }
                                let options = generation.get_options(fetch_page.clone());
                                let result = store
                                    .get_opts(&location, options)
                                    .await
                                    .map_err(anyhow::Error::from)?;
                                validate_get_result(
                                    &result,
                                    &location,
                                    &generation,
                                    object_size,
                                    &fetch_page,
                                )?;
                                let bytes = result.bytes().await.map_err(anyhow::Error::from)?;
                                let expected = usize::try_from(fetch_page.end - fetch_page.start)
                                    .map_err(|_| {
                                    anyhow::Error::new(RangeCacheError::ResponseValidation(
                                        format!(
                                            "authoritative range length {} does not fit this \
                                             platform for {}",
                                            fetch_page.end - fetch_page.start,
                                            location
                                        ),
                                    ))
                                })?;
                                if bytes.len() != expected {
                                    return Err(anyhow::Error::new(
                                        RangeCacheError::ResponseValidation(format!(
                                            "authoritative range {}..{} for {} returned {} bytes, \
                                             expected {expected}",
                                            fetch_page.start,
                                            fetch_page.end,
                                            location,
                                            bytes.len()
                                        )),
                                    ));
                                }
                                if let Some(counters) = source_counters.as_ref() {
                                    counters
                                        .remote_bytes
                                        .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                                }
                                record_object_store_read(ObjectReadKind::Range, bytes.len());
                                Ok(bytes)
                            },
                        )
                        .await?;
                    Ok::<_, RangeCacheError>((page, value))
                }
            })
            .buffered(match granularity {
                ReadGranularity::Pages => MAX_PARALLEL_PAGE_FETCHES,
                ReadGranularity::Block | ReadGranularity::Fine => MAX_PINNED_OBJECT_SMALL_READS,
            })
            .try_collect()
            .await?;

        if let [(page, value)] = fetched.as_slice() {
            let start = usize::try_from(range.start - page.start).expect("page offset fits usize");
            let end = start + requested_len;
            return Ok(value.slice(start..end));
        }

        let mut output = BytesMut::with_capacity(requested_len);
        for (page, value) in fetched {
            let copy_start = range.start.max(page.start);
            let copy_end = range.end.min(page.end);
            if copy_start >= copy_end {
                continue;
            }
            let local_start =
                usize::try_from(copy_start - page.start).expect("page offset fits usize");
            let local_end = usize::try_from(copy_end - page.start).expect("page offset fits usize");
            output.extend_from_slice(&value[local_start..local_end]);
        }
        if output.len() != requested_len {
            return Err(RangeCacheError::InvalidKey(format!(
                "page assembly for {} {}..{} produced {} bytes, expected {requested_len}",
                location,
                range.start,
                range.end,
                output.len()
            )));
        }
        Ok(output.freeze())
    }

    /// Whether small reads are backed by aligned device extents (see
    /// [`DeviceTierOptions::small_entry_extents`]).
    pub(crate) fn extents_enabled(&self) -> bool {
        let device = &self.config().device;
        device.small_read_spans && device.small_entry_extents && self.is_hybrid()
    }

    fn extent_at(&self, offset: u64, object_size: u64) -> Option<Range<u64>> {
        self.config().extent_at(offset, object_size)
    }

    /// The extents (one, or two when it crosses a boundary) that hold the
    /// small read `range`. `None` when extents are off, `range` is itself
    /// device-sized (it is a device entry of its own) or empty, or a byte of
    /// it has no usable extent.
    fn extents_for(&self, range: &Range<u64>, object_size: u64) -> Option<ExtentPair> {
        if !self.extents_enabled() || range.is_empty() {
            return None;
        }
        if usize::try_from(range.end - range.start).ok()? >= self.config().disk_min_entry_bytes() {
            return None;
        }
        let first = self.extent_at(range.start, object_size)?;
        let last = self.extent_at(range.end - 1, object_size)?;
        if first == last {
            Some((first, None))
        } else if first.end == last.start {
            Some((first, Some(last)))
        } else {
            None
        }
    }

    /// Look up one extent without admitting it to the RAM tier, counted as
    /// an extent lookup. A damaged entry (wrong length) is removed and is a
    /// miss.
    async fn extent_lookup(&self, path: &str, token: &str, extent: &Range<u64>) -> Option<Bytes> {
        let key = ImmutableRangeKey::new(path, token, extent.clone()).ok()?;
        self.extent_lookup_key(&self.storage_key(&key), extent.end - extent.start)
            .await
            .map(|(bytes, _)| bytes)
    }

    async fn extent_lookup_key(&self, storage_key: &str, len: u64) -> Option<(Bytes, Source)> {
        match self.cache.get_device(storage_key).await {
            Ok(Some((bytes, source))) if bytes.len() as u64 == len => {
                self.counters.extent_hits.fetch_add(1, Ordering::Relaxed);
                Some((bytes, source))
            }
            Ok(Some(_)) => {
                self.cache.remove(storage_key);
                self.counters
                    .corrupt_entries
                    .fetch_add(1, Ordering::Relaxed);
                self.counters.extent_misses.fetch_add(1, Ordering::Relaxed);
                None
            }
            _ => {
                self.counters.extent_misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// The device-sized span(s) that back a small read of `page` (see
    /// [`DeviceTierOptions::small_read_spans`]). With extents (3.8) the
    /// aligned extent(s) that hold it. Without them (3.7), `page` widened to
    /// the device's smallest entry on both sides, clipped to the object.
    /// `None` when the option is off, the cache has no device, `page` is
    /// itself device-sized, or the span would not be a device entry (too
    /// small an object, or larger than two smallest entries or the largest
    /// one).
    fn small_read_spans(&self, page: &Range<u64>, object_size: u64) -> Option<ExtentPair> {
        let config = self.config();
        if !config.device.small_read_spans || !self.is_hybrid() || page.is_empty() {
            return None;
        }
        if config.device.small_entry_extents {
            return self.extents_for(page, object_size);
        }
        let unit = config.disk_min_entry_bytes();
        let len = usize::try_from(page.end - page.start).ok()?;
        if len >= unit {
            return None;
        }
        let unit = unit as u64;
        let start = page.start / unit * unit;
        let end = page
            .end
            .div_ceil(unit)
            .saturating_mul(unit)
            .min(object_size);
        let span_len = usize::try_from(end.checked_sub(start)?).ok()?;
        if span_len < config.disk_min_entry_bytes()
            || span_len > config.disk_max_entry_bytes()
            || span_len > 2 * config.disk_min_entry_bytes()
            || span_len > config.max_entry_bytes
        {
            return None;
        }
        Some((start..end, None))
    }

    /// Serve the small read `page` from its device span(s) `spans`: the
    /// device copy of each when there is one, else one GET of it (shared by
    /// every small read of that span in flight) that is written to the
    /// device only. `None` on any failure: the caller then fetches `page`
    /// itself, so a span problem only costs the old exact read. With the
    /// bytes comes where they were found (a `FETCH_*` value: the store if
    /// any span was fetched, else joined if any waited on another's GET).
    async fn small_read_from_spans(
        &self,
        read: SpanRead,
        spans: ExtentPair,
        page: &Range<u64>,
    ) -> Option<(Bytes, u8)> {
        let (first, second) = spans;
        let first_read = SpanRead {
            span: first.clone(),
            ..read.clone()
        };
        // A span GET this read led was counted where it was issued (see
        // `fetch_small_read_span`), so the read reports it as counted.
        let counted = |from: u8| {
            if from == FETCH_FROM_STORE {
                FETCH_SPANS_COUNTED
            } else {
                from
            }
        };
        let Some(second) = second else {
            let (wire, from) = self.span_bytes(first_read).await?;
            return Self::slice_spans(&[(first, wire)], page).map(|bytes| (bytes, counted(from)));
        };
        let second_read = SpanRead {
            span: second.clone(),
            ..read
        };
        let (a, b) = futures::join!(self.span_bytes(first_read), self.span_bytes(second_read));
        let ((wire_a, from_a), (wire_b, from_b)) = (a?, b?);
        let rank = |from: u8| match from {
            FETCH_FROM_STORE => 3,
            FETCH_JOINED => 2,
            FETCH_FROM_DEVICE_SPAN => 1,
            _ => 0,
        };
        let from = if rank(from_a) >= rank(from_b) {
            from_a
        } else {
            from_b
        };
        Self::slice_spans(&[(first, wire_a), (second, wire_b)], page)
            .map(|bytes| (bytes, counted(from)))
    }

    /// `page` copied out of the adjacent `spans` that cover it. A copy, not
    /// a slice: the small entry is accounted at its own length, and a slice
    /// would keep the whole span alive in RAM.
    fn slice_spans(spans: &[(Range<u64>, Bytes)], page: &Range<u64>) -> Option<Bytes> {
        let mut out = BytesMut::with_capacity(usize::try_from(page.end - page.start).ok()?);
        for (span, wire) in spans {
            if wire.len() as u64 != span.end - span.start {
                return None;
            }
            let from = page.start.max(span.start);
            let to = page.end.min(span.end);
            if from >= to {
                continue;
            }
            let start = usize::try_from(from - span.start).ok()?;
            let end = usize::try_from(to - span.start).ok()?;
            out.extend_from_slice(&wire[start..end]);
        }
        (out.len() as u64 == page.end - page.start).then(|| out.freeze())
    }

    /// One span of a small read: its resident copy (counted as a span hit),
    /// else its single-flight GET (written to the device only). With
    /// extents the device is read without admitting the span to the RAM
    /// tier; 3.7 read it through the hybrid tier and evicted it after.
    async fn span_bytes(&self, read: SpanRead) -> Option<(Bytes, u8)> {
        let span = read.span.clone();
        let key = ImmutableRangeKey::new(&read.path, &read.token, span.clone()).ok()?;
        let storage_key = self.storage_key(&key);
        let span_len = usize::try_from(span.end - span.start).ok()?;
        let resident = if self.config().device.small_entry_extents {
            self.extent_lookup_key(&storage_key, span_len as u64).await
        } else {
            match self.cache.get(&storage_key, false).await {
                Ok(Some((bytes, source))) if bytes.len() == span_len => {
                    // The span is the device's copy; the RAM tier keeps only
                    // the small entries read from it.
                    if self.config().device.span_disk_only {
                        self.cache.evict_memory(&storage_key);
                    }
                    Some((bytes, source))
                }
                Ok(Some(_)) => {
                    self.cache.remove(&storage_key);
                    self.counters
                        .corrupt_entries
                        .fetch_add(1, Ordering::Relaxed);
                    None
                }
                _ => None,
            }
        };
        let (wire, from) = match resident {
            Some((bytes, source)) => {
                self.counters
                    .small_read_span_hits
                    .fetch_add(1, Ordering::Relaxed);
                let from = if source == Source::Disk {
                    FETCH_FROM_DEVICE_SPAN
                } else {
                    FETCH_FROM_MEMORY_SPAN
                };
                (bytes, from)
            }
            None => {
                let cache = self.clone();
                let fetch = async move { cache.fetch_small_read_span(read).await }
                    .boxed()
                    .shared();
                let flight = {
                    let mut flights = self.span_flights.lock().unwrap();
                    let full = flights.len() >= MAX_SMALL_READ_SPAN_FLIGHTS;
                    match flights.entry(storage_key.clone()) {
                        std::collections::hash_map::Entry::Occupied(entry) => {
                            Some((entry.get().clone(), FETCH_JOINED))
                        }
                        std::collections::hash_map::Entry::Vacant(_) if full => None,
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert(fetch.clone());
                            Some((fetch.clone(), FETCH_FROM_STORE))
                        }
                    }
                };
                match flight {
                    Some((flight, from)) => {
                        let result = flight.clone().await;
                        let mut flights = self.span_flights.lock().unwrap();
                        if flights
                            .get(&storage_key)
                            .is_some_and(|current| current.ptr_eq(&flight))
                        {
                            flights.remove(&storage_key);
                        }
                        (result?, from)
                    }
                    None => (fetch.await?, FETCH_FROM_STORE),
                }
            }
        };
        (wire.len() == span_len).then_some((wire, from))
    }

    /// One authoritative GET of a small read's device span, validated as an
    /// exact read is, then written to the device only.
    async fn fetch_small_read_span(&self, read: SpanRead) -> Option<Bytes> {
        let SpanRead {
            store,
            location,
            generation,
            object_size,
            span,
            path,
            token,
            remote_limit,
            gate_kind,
            counters,
        } = read;
        let expected = usize::try_from(span.end - span.start).ok()?;
        let bytes =
            match crate::fresh_objects::read(&store, &location, &generation, object_size, &span) {
                Some(bytes) => bytes,
                None => {
                    let _permit = match remote_limit {
                        Some(limit) => Some(
                            crate::statement_waits::acquire_gate_owned(limit, gate_kind)
                                .await
                                .ok()?,
                        ),
                        None => None,
                    };
                    if let Some(counters) = counters.as_ref() {
                        counters.remote_requests.fetch_add(1, Ordering::Relaxed);
                    }
                    // Counted where it is issued: a small read across an
                    // extent boundary leads two of these, and a body this
                    // process just uploaded (above) issues none.
                    self.counters.outer_fetches.fetch_add(1, Ordering::Relaxed);
                    let options = generation.get_options(span.clone());
                    let result = store.get_opts(&location, options).await.ok()?;
                    validate_get_result(&result, &location, &generation, object_size, &span)
                        .ok()?;
                    let bytes = result.bytes().await.ok()?;
                    if bytes.len() != expected {
                        return None;
                    }
                    if let Some(counters) = counters.as_ref() {
                        counters
                            .remote_bytes
                            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                    }
                    record_object_store_read(ObjectReadKind::Range, bytes.len());
                    self.counters
                        .small_read_span_fetches
                        .fetch_add(1, Ordering::Relaxed);
                    bytes
                }
            };
        if bytes.len() != expected {
            return None;
        }
        if self.config().device.small_entry_extents {
            // An extent lives on the device only, whatever span_disk_only says.
            let _ = self.insert_disk_only(&path, &token, span, bytes.clone());
        } else {
            self.persist_span(&path, &token, span, bytes.clone());
        }
        Some(bytes)
    }

    /// Read one generation-pinned range.
    pub async fn get(
        &self,
        object_path: &str,
        generation: &str,
        range: Range<u64>,
    ) -> Result<Option<Bytes>, RangeCacheError> {
        let key = ImmutableRangeKey::new(object_path, generation, range)?;
        self.get_key(&key).await
    }

    /// Read one prevalidated range key.
    pub async fn get_key(&self, key: &ImmutableRangeKey) -> Result<Option<Bytes>, RangeCacheError> {
        self.get_key_counted(key, true).await
    }

    /// A lookup whose miss is not counted, for a caller that reads every
    /// miss through [`Self::get_or_fetch_traced`] next (which counts it):
    /// one miss, not two, per range neither tier holds. Hits are counted.
    pub(crate) async fn probe(
        &self,
        object_path: &str,
        generation: &str,
        range: Range<u64>,
    ) -> Result<Option<Bytes>, RangeCacheError> {
        let key = ImmutableRangeKey::new(object_path, generation, range)?;
        self.get_key_counted(&key, false).await
    }

    async fn get_key_counted(
        &self,
        key: &ImmutableRangeKey,
        count_miss: bool,
    ) -> Result<Option<Bytes>, RangeCacheError> {
        key.validate()?;
        let miss = |counters: &RangeCacheCounters| {
            if count_miss {
                counters.misses.fetch_add(1, Ordering::Relaxed);
            }
        };
        if !self.can_cache_key(key) {
            if count_miss {
                self.counters
                    .admission_rejections
                    .fetch_add(1, Ordering::Relaxed);
            }
            miss(&self.counters);
            return Ok(None);
        }
        let storage_key = self.storage_key(key);
        let memory_only =
            self.memory_only(usize::try_from(key.len()).expect("key validation checked usize"));
        let Some((value, source)) = self.cache.get(&storage_key, memory_only).await? else {
            miss(&self.counters);
            return Ok(None);
        };
        self.record_source(source);
        if self.validate_value(key, &value).is_err() {
            self.cache.remove(&storage_key);
            self.counters
                .corrupt_entries
                .fetch_add(1, Ordering::Relaxed);
            miss(&self.counters);
            return Ok(None);
        }
        Ok(Some(value))
    }

    /// Insert one generation-pinned range. `Ok(false)` means the value is
    /// valid but outside this cache's hard admission limits.
    pub fn insert(
        &self,
        object_path: &str,
        generation: &str,
        range: Range<u64>,
        value: Bytes,
    ) -> Result<bool, RangeCacheError> {
        let key = ImmutableRangeKey::new(object_path, generation, range)?;
        self.insert_key(&key, value)
    }

    pub fn insert_key(
        &self,
        key: &ImmutableRangeKey,
        value: Bytes,
    ) -> Result<bool, RangeCacheError> {
        key.validate()?;
        self.validate_value(key, &value)?;
        if !self.can_cache_key(key) {
            self.counters
                .admission_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let memory_only = self.memory_only(value.len());
        let device = self.is_hybrid() && !memory_only;
        if device {
            self.counters
                .disk_eligible_bytes
                .fetch_add(value.len() as u64, Ordering::Relaxed);
        }
        self.cache.insert(self.storage_key(key), value, memory_only);
        self.counters.inserts.fetch_add(1, Ordering::Relaxed);
        if device {
            self.refresh_index_reservation(false);
        }
        Ok(true)
    }

    /// Write a device-eligible range to a hybrid cache's device only, never
    /// to its RAM tier. `Ok(false)` when it would not reach the device (a
    /// memory-only cache or a length routed to memory).
    pub fn insert_disk_only(
        &self,
        object_path: &str,
        generation: &str,
        range: Range<u64>,
        value: Bytes,
    ) -> Result<bool, RangeCacheError> {
        let key = ImmutableRangeKey::new(object_path, generation, range)?;
        self.validate_value(&key, &value)?;
        if !self.is_hybrid() || self.memory_only(value.len()) || !self.can_cache_key(&key) {
            return Ok(false);
        }
        let len = value.len() as u64;
        if !self.cache.insert_disk_only(self.storage_key(&key), value) {
            self.counters
                .admission_rejections
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        self.counters
            .disk_eligible_bytes
            .fetch_add(len, Ordering::Relaxed);
        self.counters
            .disk_only_inserts
            .fetch_add(1, Ordering::Relaxed);
        self.refresh_index_reservation(false);
        Ok(true)
    }

    /// Persist a warm-up span: device only with
    /// [`DeviceTierOptions::span_disk_only`], else a plain insert (3.5.4).
    fn persist_span(&self, path: &str, token: &str, span: Range<u64>, wire: Bytes) {
        // Refused by admission: only a later miss.
        let _ = if self.config().device.span_disk_only {
            self.insert_disk_only(path, token, span, wire)
        } else {
            self.insert(path, token, span, wire)
        };
    }

    /// Look up a persisted warm-up span. With
    /// [`DeviceTierOptions::span_disk_only`] a span found on the device is
    /// not kept in the RAM tier: its blocks are what queries read.
    async fn get_span(
        &self,
        path: &str,
        token: &str,
        span: Range<u64>,
    ) -> Result<Option<Bytes>, RangeCacheError> {
        let key = ImmutableRangeKey::new(path, token, span)?;
        let found = self.get_key(&key).await?;
        if let Some(bytes) = &found {
            if self.config().device.span_disk_only
                && self.is_hybrid()
                && !self.memory_only(bytes.len())
            {
                self.cache.evict_memory(&self.storage_key(&key));
            }
        }
        Ok(found)
    }

    /// Read-through cache with Foyer single-flight on a cold key.
    ///
    /// The supplied future fetches the authoritative exact range. Its result
    /// must have precisely the key's length; a short/long object-store response
    /// is rejected and never admitted.
    pub async fn get_or_fetch<F, Fut, E>(
        &self,
        object_path: &str,
        generation: &str,
        range: Range<u64>,
        fetch: F,
    ) -> Result<Bytes, RangeCacheError>
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<Bytes, E>> + Send + 'static,
        E: Into<anyhow::Error>,
    {
        let key = ImmutableRangeKey::new(object_path, generation, range)?;
        // The fetch runs on the cache's task, outside the statement's scope:
        // a waiter gives up at its own deadline (see `interruptible`).
        interruptible(self.get_or_fetch_key_traced(&key, fetch, None)).await
    }

    /// [`Self::get_or_fetch`] whose fetch reports in `origin` where it found
    /// the bytes (a `FETCH_*` value), so that a small read served from a
    /// device span counts as a device hit and not as a miss and an
    /// object-store fetch, and a read that joined another's GET is not
    /// counted as a fetch of its own (3.8). 3.7 counted every such read as
    /// a miss and a remote fetch, which made the NVMe tier look unused
    /// (`disk_hit` 0 while it served half of the misses).
    pub(crate) async fn get_or_fetch_traced<F, Fut, E>(
        &self,
        object_path: &str,
        generation: &str,
        range: Range<u64>,
        origin: FetchOrigin,
        fetch: F,
    ) -> Result<Bytes, RangeCacheError>
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<Bytes, E>> + Send + 'static,
        E: Into<anyhow::Error>,
    {
        let key = ImmutableRangeKey::new(object_path, generation, range)?;
        interruptible(self.get_or_fetch_key_traced(&key, fetch, Some(origin))).await
    }

    pub async fn get_or_fetch_key<F, Fut, E>(
        &self,
        key: &ImmutableRangeKey,
        fetch: F,
    ) -> Result<Bytes, RangeCacheError>
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<Bytes, E>> + Send + 'static,
        E: Into<anyhow::Error>,
    {
        self.get_or_fetch_key_traced(key, fetch, None).await
    }

    async fn get_or_fetch_key_traced<F, Fut, E>(
        &self,
        key: &ImmutableRangeKey,
        fetch: F,
        origin: Option<FetchOrigin>,
    ) -> Result<Bytes, RangeCacheError>
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<Bytes, E>> + Send + 'static,
        E: Into<anyhow::Error>,
    {
        key.validate()?;
        let expected = usize::try_from(key.len()).expect("key validation checked usize");
        if !self.can_cache_key(key) {
            self.counters
                .admission_rejections
                .fetch_add(1, Ordering::Relaxed);
            let value = fetch()
                .await
                .map_err(|error| RangeCacheError::Fetch(error.into()))?;
            self.validate_value(key, &value)?;
            self.counters.outer_fetches.fetch_add(1, Ordering::Relaxed);
            return Ok(value);
        }

        let storage_key = self.storage_key(key);
        let path = key.object_path.clone();
        let start = key.range.start;
        let end = key.range.end;
        let counters = self.counters.clone();
        let memory_only = self.memory_only(expected);
        let memory_first =
            self.is_hybrid() && !memory_only && self.config().device.memory_first_hits;
        let fetch_origin = origin.clone();
        // A fetch may run on another task: it carries the wait account of
        // the statement that started it.
        let waits = crate::statement_waits::current();
        let (value, source) = self
            .cache
            .get_or_fetch(
                &storage_key,
                move || async move {
                    let fetched = crate::statement_waits::scoped(waits, fetch())
                        .await
                        .map_err(Into::into);
                    let from = fetch_origin
                        .as_ref()
                        .map_or(FETCH_FROM_STORE, |origin| origin.load(Ordering::Acquire));
                    if from == FETCH_FROM_STORE {
                        counters.outer_fetches.fetch_add(1, Ordering::Relaxed);
                    }
                    let value = fetched?;
                    if value.len() != expected {
                        return Err(anyhow::anyhow!(
                            "authoritative range length mismatch for {path} {start}..{end}: \
                         expected {expected}, found {}",
                            value.len()
                        ));
                    }
                    Ok::<Bytes, anyhow::Error>(value)
                },
                memory_only,
                memory_first,
            )
            .await?;
        // The leader's fetch filled `origin` before its value was published.
        let counted = match (source, origin) {
            (Source::Outer, Some(origin)) => match origin.load(Ordering::Acquire) {
                FETCH_FROM_DEVICE_SPAN => Source::Disk,
                FETCH_FROM_MEMORY_SPAN => Source::Memory,
                _ => Source::Outer,
            },
            _ => source,
        };
        self.record_source(counted);
        if self.is_hybrid() && !memory_only {
            match source {
                Source::Outer => {
                    self.counters
                        .disk_eligible_bytes
                        .fetch_add(expected as u64, Ordering::Relaxed);
                    self.refresh_index_reservation(false);
                }
                Source::Memory if memory_first => {
                    self.counters
                        .memory_first_hits
                        .fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
        }
        if let Err(error) = self.validate_value(key, &value) {
            self.cache.remove(&storage_key);
            self.counters
                .corrupt_entries
                .fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }
        Ok(value)
    }

    /// Remove the exact generation/range key from both tiers.
    pub fn remove(
        &self,
        object_path: &str,
        generation: &str,
        range: Range<u64>,
    ) -> Result<(), RangeCacheError> {
        let key = ImmutableRangeKey::new(object_path, generation, range)?;
        self.cache.remove(&self.storage_key(&key));
        Ok(())
    }

    /// Destroy all resident and on-disk entries. The cache remains a
    /// reconstructible optimization; authoritative objects are untouched.
    pub async fn clear(&self) -> Result<(), RangeCacheError> {
        // Evict first so Foyer's in-memory usage counters are decremented.
        // `HybridCache::clear` currently delegates to `Cache::clear`, whose
        // accounting is stale in Foyer 0.22 after draining the shards.
        self.clear_memory();
        self.cache.destroy_storage().await?;
        Ok(())
    }

    /// Gracefully flush/close the Foyer store. Drop all clones before reopening
    /// the same directory so the process-exclusive directory lock is released.
    pub async fn close(&self) -> Result<(), RangeCacheError> {
        self.cache.close().await?;
        Ok(())
    }

    fn can_cache_key(&self, key: &ImmutableRangeKey) -> bool {
        let Ok(len) = usize::try_from(key.len()) else {
            return false;
        };
        if len == 0 || len > self.config().max_entry_bytes {
            return false;
        }
        if self.is_hybrid() && !self.memory_only(len) {
            return true;
        }
        // Every storage key has the same length (`storage_key`), so the
        // fit is decided without hashing the key a second time per lookup.
        STORAGE_KEY_BYTES.saturating_add(len) <= self.memory_capacity_bytes()
    }

    /// Whether an entry of `len` bytes stays in memory. The persistent index
    /// itself lives in RAM: writing arbitrary tiny values to the device would
    /// make its entry count proportional to device bytes and invalidate the
    /// configured bound, so a hybrid cache keeps them in its memory tier.
    ///
    /// An entry above [`RangeCacheConfig::disk_max_entry_bytes`] stays in
    /// memory too. Routing remains a function of the length alone.
    fn memory_only(&self, len: usize) -> bool {
        self.is_hybrid()
            && (len < self.config().disk_min_entry_bytes()
                || len > self.config().disk_max_entry_bytes())
    }

    fn validate_value(
        &self,
        key: &ImmutableRangeKey,
        value: &Bytes,
    ) -> Result<(), RangeCacheError> {
        let expected = usize::try_from(key.len()).expect("key validation checked usize");
        if value.len() == expected {
            return Ok(());
        }
        Err(RangeCacheError::ValueLengthMismatch {
            path: key.object_path.clone(),
            start: key.range.start,
            end: key.range.end,
            expected,
            actual: value.len(),
        })
    }

    fn storage_key(&self, key: &ImmutableRangeKey) -> String {
        let storage_key = self.storage_key_unchecked(key);
        debug_assert_eq!(storage_key.len(), STORAGE_KEY_BYTES);
        storage_key
    }

    fn storage_key_unchecked(&self, key: &ImmutableRangeKey) -> String {
        let mut hasher = blake3::Hasher::new();
        hash_part(&mut hasher, CACHE_KEY_FORMAT);
        hash_part(&mut hasher, self.config.key_namespace.as_bytes());
        hash_part(&mut hasher, key.object_path.as_bytes());
        hash_part(&mut hasher, key.generation.as_bytes());
        hasher.update(&key.range.start.to_le_bytes());
        hasher.update(&key.range.end.to_le_bytes());
        format!(
            "nr1:{}:{:016x}:{:016x}",
            hasher.finalize().to_hex(),
            key.range.start,
            key.range.end
        )
    }

    fn record_source(&self, source: Source) {
        match source {
            Source::Memory => {
                self.counters.memory_hits.fetch_add(1, Ordering::Relaxed);
            }
            Source::Disk => {
                self.counters.disk_hits.fetch_add(1, Ordering::Relaxed);
            }
            Source::Outer => {
                self.counters.misses.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Generation-pinned, range-only view of one object-store object.
///
/// Construction performs (or consumes) one HEAD and freezes its location,
/// size, and version/ETag. Every authoritative GET carries that generation
/// precondition and its response shape is checked before bytes can reach a
/// decoder or the shared RAM/NVMe cache. Cache failures fall back to a direct
/// GET only when [`RangeCacheError::is_local_failure`] identifies them as
/// reconstructible local failures.
#[derive(Default)]
struct PinnedObjectRangeCounters {
    logical_requests: AtomicU64,
    logical_bytes: AtomicU64,
    remote_requests: AtomicU64,
    remote_bytes: AtomicU64,
}

/// Per-source I/O accounting. Logical bytes are exact caller-visible ranges;
/// remote bytes are authoritative object-store payloads and may be larger due
/// to aligned cache pages. Cache hits increase only the logical counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PinnedObjectRangeStats {
    pub logical_requests: u64,
    pub logical_bytes: u64,
    pub remote_requests: u64,
    pub remote_bytes: u64,
}

tokio::task_local! {
    static BACKGROUND_READ: ();
}

/// Reads a background task may have in flight across the whole process.
const BACKGROUND_READ_PERMITS: usize = 2;

/// Queries currently waiting on background work; while any is, background
/// reads run at full speed.
static BACKGROUND_READ_AWAITED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Held by a query that waits for background work (a count waiting for the
/// seed it needs): background reads stop yielding until it is dropped.
#[derive(Debug)]
pub struct AwaitingBackground(());

impl AwaitingBackground {
    pub fn new() -> Self {
        BACKGROUND_READ_AWAITED.fetch_add(1, Ordering::Relaxed);
        Self(())
    }
}

impl Default for AwaitingBackground {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for AwaitingBackground {
    fn drop(&mut self) {
        BACKGROUND_READ_AWAITED.fetch_sub(1, Ordering::Relaxed);
    }
}

fn background_read_gate() -> &'static Semaphore {
    static GATE: std::sync::OnceLock<Semaphore> = std::sync::OnceLock::new();
    GATE.get_or_init(|| Semaphore::new(BACKGROUND_READ_PERMITS))
}

/// Run `work` as background maintenance: every pinned range read it issues
/// (cache hits included) waits for one of [`BACKGROUND_READ_PERMITS`]
/// process-wide permits, so a corpus-sized background pass (a node-count
/// seed) trickles instead of taking the object-store bandwidth queries need,
/// unless a query is waiting for it (see [`AwaitingBackground`]).
pub async fn background_reads<F: std::future::Future>(work: F) -> F::Output {
    BACKGROUND_READ.scope((), work).await
}

/// `NAMIDB_RANGE_READ_INTERRUPTIBLE=0`: start pinned range reads whatever
/// the reading query's deadline or cancel flag says (3.5.4 behaviour).
fn range_read_interruptible() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("NAMIDB_RANGE_READ_INTERRUPTIBLE").as_deref(),
            Ok("0" | "false" | "off")
        )
    })
}

/// `Err` with the query's interrupt (timeout, cancel, memory) when a guard
/// in scope on this task has fired and interruptible reads are on.
#[inline]
fn check_read_interrupt() -> crate::error::Result<()> {
    if crate::cancel::interrupted().is_none() || !range_read_interruptible() {
        return Ok(());
    }
    crate::cancel::check()
}

#[derive(Clone)]
pub struct PinnedObjectRangeSource {
    store: Arc<dyn ObjectStore>,
    meta: ObjectMeta,
    generation: PinnedObjectGeneration,
    range_cache: Option<ImmutableRangeCache>,
    remote_limit: Arc<Semaphore>,
    small_remote_limit: Arc<Semaphore>,
    counters: Arc<PinnedObjectRangeCounters>,
}

impl fmt::Debug for PinnedObjectRangeSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedObjectRangeSource")
            .field("location", &self.meta.location)
            .field("object_size", &self.meta.size)
            .field("generation", &self.generation)
            .field("range_cache", &self.range_cache.is_some())
            .field("remote_concurrency", &object_range_reads())
            .field("stats", &self.stats())
            .finish()
    }
}

impl PinnedObjectRangeSource {
    /// HEAD `location` exactly once and open it against the process-wide
    /// RAM/NVMe page cache.
    pub async fn open(
        store: Arc<dyn ObjectStore>,
        location: ObjectPath,
    ) -> crate::error::Result<Self> {
        let meta = store.head(&location).await?;
        if meta.location != location {
            return Err(crate::error::Error::Corrupted {
                path: location.to_string(),
                detail: format!(
                    "HEAD returned metadata for unexpected location {}",
                    meta.location
                ),
            });
        }
        Self::from_meta(store, meta).await
    }

    /// Open from metadata already fixed by a caller's HEAD/list operation.
    pub async fn from_meta(
        store: Arc<dyn ObjectStore>,
        meta: ObjectMeta,
    ) -> crate::error::Result<Self> {
        let range_cache = resolved_shared_range_cache(&meta).await?;
        Self::from_meta_with_cache(store, meta, range_cache)
    }

    /// Open metadata for a content-addressed/create-only object path.
    ///
    /// Some local/object-store adapters do not expose an ETag or version even
    /// though NamiDB SST names contain a fresh UUID and are never overwritten.
    /// Callers must opt into that stronger path-level invariant explicitly;
    /// mutable locations must use [`Self::from_meta`].
    pub async fn from_immutable_meta(
        store: Arc<dyn ObjectStore>,
        meta: ObjectMeta,
    ) -> crate::error::Result<Self> {
        let range_cache = resolved_shared_range_cache(&meta).await?;
        Self::from_meta_with_cache_and_generation(
            store,
            meta,
            PinnedObjectGeneration::ImmutablePath,
            range_cache,
        )
    }

    /// Open a NamiDB create-only UUID object, preferring a backend generation
    /// token and falling back to the explicit immutable-path invariant only
    /// when metadata exposes neither version nor ETag.
    ///
    /// A store registered through [`mark_store_paths_immutable`] asserts the
    /// path-level invariant for every object it holds, so the backend token
    /// adds no safety there — and a stat-derived local ETag actively fails
    /// healthy reads on FUSE-backed bind mounts, whose synthetic inode churns
    /// under an unmodified file. Marked stores therefore open with
    /// [`Self::from_immutable_meta`] semantics (shared cache on, no remote
    /// precondition) unless `NAMIDB_LOCAL_ETAG_PIN=1|true` restores the
    /// generation pin.
    pub async fn from_create_only_meta(
        store: Arc<dyn ObjectStore>,
        meta: ObjectMeta,
    ) -> crate::error::Result<Self> {
        if store_paths_marked_immutable(&store) && !local_etag_pin_forced() {
            return Self::from_immutable_meta(store, meta).await;
        }
        match PinnedObjectGeneration::from_meta(&meta) {
            Ok(generation) => {
                let range_cache = resolved_shared_range_cache(&meta).await?;
                Self::from_meta_with_cache_and_generation(store, meta, generation, range_cache)
            }
            // Neither version nor ETag: immutability is inferred from NamiDB's
            // create-only naming, not asserted by a backend generation. The
            // shared cache would key these reads by path+range alone — a
            // constant token — so two contents at one path would collide, and
            // no remote precondition exists to catch a violated assumption.
            // Read authoritatively and never touch the shared cache; callers
            // that can genuinely assert path immutability use
            // `from_immutable_meta` instead.
            Err(_) => Self::from_meta_with_cache_and_generation(
                store,
                meta,
                PinnedObjectGeneration::ImmutablePath,
                None,
            ),
        }
    }

    /// Explicit cache injection for readers that already own cache policy and
    /// for deterministic tests.
    pub(crate) fn from_meta_with_cache(
        store: Arc<dyn ObjectStore>,
        meta: ObjectMeta,
        range_cache: Option<ImmutableRangeCache>,
    ) -> crate::error::Result<Self> {
        let generation = PinnedObjectGeneration::from_meta(&meta).map_err(|error| {
            crate::error::Error::precondition(format!(
                "pinned range reads require an object version or ETag for {}: {error}",
                meta.location
            ))
        })?;
        Self::from_meta_with_cache_and_generation(store, meta, generation, range_cache)
    }

    fn from_meta_with_cache_and_generation(
        store: Arc<dyn ObjectStore>,
        meta: ObjectMeta,
        generation: PinnedObjectGeneration,
        range_cache: Option<ImmutableRangeCache>,
    ) -> crate::error::Result<Self> {
        if meta.location.as_ref().is_empty() {
            return Err(crate::error::Error::precondition(
                "pinned object range source requires a non-empty location",
            ));
        }
        generation.cache_token().map_err(|error| {
            crate::error::Error::precondition(format!(
                "invalid generation pin for {}: {error}",
                meta.location
            ))
        })?;
        Ok(Self {
            store,
            meta,
            generation,
            range_cache,
            remote_limit: Arc::new(Semaphore::new(object_range_reads())),
            small_remote_limit: Arc::new(Semaphore::new(object_small_reads())),
            counters: Arc::new(PinnedObjectRangeCounters::default()),
        })
    }

    /// Whether reads of this object go through a range cache (3.6 c-v2).
    pub fn caches_ranges(&self) -> bool {
        self.range_cache.is_some()
    }

    pub fn metadata(&self) -> &ObjectMeta {
        &self.meta
    }

    pub fn location(&self) -> &ObjectPath {
        &self.meta.location
    }

    pub fn object_size(&self) -> u64 {
        self.meta.size
    }

    pub fn generation(&self) -> &PinnedObjectGeneration {
        &self.generation
    }

    /// Whether reads may consult the shared range cache. False for inferred
    /// immutability, whose constructor refuses the cache by contract. Read
    /// paths never branch on it; the sidecar warm-up (3.6 c-cold) does, so
    /// it does not read what it could not keep.
    pub(crate) fn has_range_cache(&self) -> bool {
        self.range_cache.is_some()
    }

    /// The store scope a process-wide cache keyed by this object's location
    /// must add ([`cache_store_token`]): generations are unique only within
    /// one store.
    pub(crate) fn store_scope(&self) -> String {
        cache_store_token(&self.store)
    }

    pub fn stats(&self) -> PinnedObjectRangeStats {
        PinnedObjectRangeStats {
            logical_requests: self.counters.logical_requests.load(Ordering::Relaxed),
            logical_bytes: self.counters.logical_bytes.load(Ordering::Relaxed),
            remote_requests: self.counters.remote_requests.load(Ordering::Relaxed),
            remote_bytes: self.counters.remote_bytes.load(Ordering::Relaxed),
        }
    }

    /// Read one exact half-open range from the frozen object generation.
    pub async fn read_range(&self, range: Range<u64>) -> crate::error::Result<Bytes> {
        self.read_range_as(range, ReadGranularity::Pages).await
    }

    /// [`Self::read_range`] with an explicit cache granularity.
    pub async fn read_range_as(
        &self,
        range: Range<u64>,
        granularity: ReadGranularity,
    ) -> crate::error::Result<Bytes> {
        // A query past its deadline (or cancelled) starts no more reads.
        // Checked here, per range, and never inside the single-flight
        // fetch below: other queries waiting on the same entry must not
        // inherit this query's interrupt.
        check_read_interrupt()?;
        let _background = match BACKGROUND_READ.try_with(|_| ()) {
            Ok(()) if BACKGROUND_READ_AWAITED.load(Ordering::Relaxed) == 0 => Some(
                background_read_gate()
                    .acquire()
                    .await
                    .expect("background read gate is never closed"),
            ),
            _ => None,
        };
        let result = self.read_range_inner(range, granularity).await;
        if result.is_err() {
            // The metadata this source pins may have come from the
            // process-wide HEAD cache. Whatever failed, never let a cached
            // HEAD outlive a failed read: the next open asks the store again.
            forget_create_only_head(&self.store, &self.meta.location);
        }
        result
    }

    async fn read_range_inner(
        &self,
        range: Range<u64>,
        granularity: ReadGranularity,
    ) -> crate::error::Result<Bytes> {
        self.validate_range(&range)?;
        self.counters
            .logical_requests
            .fetch_add(1, Ordering::Relaxed);
        if range.is_empty() {
            return Ok(Bytes::new());
        }

        let bytes = if let Some(cache) = &self.range_cache {
            match cache
                .read_object_range_limited(
                    self.store.clone(),
                    &self.meta.location,
                    &self.generation,
                    self.meta.size,
                    range.clone(),
                    Some(match granularity {
                        ReadGranularity::Pages => self.remote_limit.clone(),
                        ReadGranularity::Block | ReadGranularity::Fine => {
                            self.small_remote_limit.clone()
                        }
                    }),
                    Some(self.counters.clone()),
                    granularity,
                )
                .await
            {
                Ok(bytes) => self.validate_length(range.clone(), bytes)?,
                Err(error) if error.is_local_failure() => {
                    tracing::warn!(
                        path = %self.meta.location,
                        start = range.start,
                        end = range.end,
                        error = %error,
                        "local range-cache failure; retrying pinned authoritative range"
                    );
                    self.direct_read(range.clone())
                        .await
                        .map_err(statement_interrupt_or)?
                }
                Err(error) => {
                    return Err(statement_interrupt_or(pinned_range_cache_error(
                        &self.meta.location,
                        error,
                    )));
                }
            }
        } else {
            self.direct_read(range.clone())
                .await
                .map_err(statement_interrupt_or)?
        };
        self.counters
            .logical_bytes
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(bytes)
    }

    /// Read a batch in input order. Physical authoritative GETs across the
    /// complete source are additionally guarded by the shared 16-permit
    /// semaphore, including page-normalized cache misses.
    pub async fn read_ranges(&self, ranges: &[Range<u64>]) -> crate::error::Result<Vec<Bytes>> {
        self.read_ranges_as(ranges, ReadGranularity::Pages).await
    }

    /// [`Self::read_ranges`] with an explicit cache granularity. Small-read
    /// granularities run up to [`MAX_PINNED_OBJECT_SMALL_READS`] at once.
    pub async fn read_ranges_as(
        &self,
        ranges: &[Range<u64>],
        granularity: ReadGranularity,
    ) -> crate::error::Result<Vec<Bytes>> {
        let concurrency = match granularity {
            ReadGranularity::Pages => object_range_reads(),
            ReadGranularity::Block | ReadGranularity::Fine => object_small_reads(),
        };
        stream::iter(ranges.iter().cloned())
            .map(|range| self.read_range_as(range, granularity))
            .buffered(concurrency)
            .try_collect()
            .await
    }

    /// [`Self::read_ranges_as`] with [`ReadGranularity::Fine`], fetching
    /// the missing fine pages in runs: every distinct fine page the ranges
    /// touch is looked up first; the missing ones are grouped into runs of
    /// neighbouring pages (gaps of at most `FINE_COALESCE_MAX_GAP_PAGES`
    /// pages, at most `FINE_COALESCE_MAX_SPAN_BYTES` per run), one GET per
    /// run, and each page is admitted as the ordinary Fine entry a later
    /// read finds. Pages inside a run go through the cache's single-flight
    /// read, so a page another reader is fetching is awaited, not read
    /// again, and a run whose pages all turned up meanwhile issues no GET.
    /// Scattered row reads that cost one request per 16 KiB page (several
    /// thousand for a large exact re-rank) cost one per run. Gap pages a run
    /// reads through are not admitted. Without a range cache this is
    /// [`Self::read_ranges_as`].
    pub async fn read_fine_coalesced(
        &self,
        ranges: &[Range<u64>],
    ) -> crate::error::Result<Vec<Bytes>> {
        self.read_fine_coalesced_with(
            ranges,
            FINE_COALESCE_MAX_SPAN_BYTES,
            FINE_COALESCE_MAX_GAP_PAGES,
        )
        .await
    }

    /// [`Self::read_fine_coalesced`] with explicit run limits.
    pub async fn read_fine_coalesced_with(
        &self,
        ranges: &[Range<u64>],
        max_span: u64,
        max_gap_pages: u64,
    ) -> crate::error::Result<Vec<Bytes>> {
        let Some(cache) = self.range_cache.clone() else {
            return self.read_ranges_as(ranges, ReadGranularity::Fine).await;
        };
        for range in ranges {
            self.validate_range(range)?;
        }
        check_read_interrupt()?;
        let _background = match BACKGROUND_READ.try_with(|_| ()) {
            Ok(()) if BACKGROUND_READ_AWAITED.load(Ordering::Relaxed) == 0 => Some(
                background_read_gate()
                    .acquire()
                    .await
                    .expect("background read gate is never closed"),
            ),
            _ => None,
        };
        let result = self
            .read_fine_coalesced_inner(&cache, ranges, max_span, max_gap_pages)
            .await;
        if result.is_err() {
            forget_create_only_head(&self.store, &self.meta.location);
        }
        result
    }

    async fn read_fine_coalesced_inner(
        &self,
        cache: &ImmutableRangeCache,
        ranges: &[Range<u64>],
        max_span: u64,
        max_gap_pages: u64,
    ) -> crate::error::Result<Vec<Bytes>> {
        let page_size = FINE_RANGE_PAGE_BYTES
            .min(cache.config().page_size_bytes as u64)
            .max(1);
        let size = self.meta.size;
        let page_of = |start: u64| start..start.saturating_add(page_size).min(size);
        let mut starts: Vec<u64> = ranges
            .iter()
            .filter(|range| !range.is_empty())
            .flat_map(|range| {
                (range.start / page_size..range.end.div_ceil(page_size)).map(|p| p * page_size)
            })
            .collect();
        starts.sort_unstable();
        starts.dedup();
        let token = format!(
            "{}@{}",
            self.generation
                .cache_token()
                .map_err(|error| pinned_range_cache_error(&self.meta.location, error))?,
            cache_store_token(&self.store)
        );
        let path = self.meta.location.to_string();
        let mut values: Vec<Option<Bytes>> = vec![None; starts.len()];
        for (slot, start) in values.iter_mut().zip(&starts) {
            let page = page_of(*start);
            // A local cache failure is only a miss here. The miss is counted
            // once, by the run's read-through below.
            if let Ok(Some(bytes)) = cache.probe(&path, &token, page.clone()).await {
                if bytes.len() as u64 == page.end - page.start {
                    *slot = Some(bytes);
                }
            }
        }
        // 3.8: pages not in RAM from their device extents.
        let mut found_extents = std::collections::HashSet::new();
        if cache.extents_enabled() {
            let missing: Vec<usize> = (0..starts.len())
                .filter(|slot| values[*slot].is_none())
                .collect();
            let pages: Vec<Range<u64>> =
                missing.iter().map(|slot| page_of(starts[*slot])).collect();
            let (served, found) = self.ranges_from_extents(cache, &path, &token, &pages).await;
            for (slot, bytes) in missing.iter().zip(served) {
                if bytes.is_some() {
                    values[*slot] = bytes;
                }
            }
            found_extents = found;
        }
        let hits = values.iter().filter(|value| value.is_some()).count();
        // Runs of missing pages: `(first slot, end slot)` over `starts`.
        let mut runs: Vec<Vec<usize>> = Vec::new();
        for (slot, start) in starts.iter().enumerate() {
            if values[slot].is_some() {
                continue;
            }
            let joins = runs.last().is_some_and(|run| {
                let first = starts[*run.first().expect("runs are never empty")];
                let last = starts[*run.last().expect("runs are never empty")];
                start - last <= (max_gap_pages + 1) * page_size
                    && page_of(*start).end - first <= max_span.max(page_size)
            });
            if joins {
                runs.last_mut().expect("checked").push(slot);
            } else {
                runs.push(vec![slot]);
            }
        }
        crate::vector_telemetry::record_fine_coalesced(starts.len(), hits, runs.len());
        let found_extents = &found_extents;
        let fetched: Vec<Vec<(usize, Bytes)>> = stream::iter(runs.into_iter().map(|run| {
            let span = starts[run[0]]..page_of(starts[*run.last().expect("non-empty")]).end;
            let pages: Vec<(usize, Range<u64>)> = run
                .iter()
                .map(|slot| (*slot, page_of(starts[*slot])))
                .collect();
            // With extents the run is widened to whole extents, which go to
            // the device.
            let (span, extents) = if cache.extents_enabled() {
                let ranges: Vec<Range<u64>> = pages.iter().map(|(_, page)| page.clone()).collect();
                self.extents_to_persist(cache, &ranges, found_extents, span)
            } else {
                (span, Vec::new())
            };
            self.read_fine_run(cache, &path, &token, span, pages, extents)
        }))
        .buffer_unordered(MAX_PINNED_OBJECT_SMALL_READS)
        .try_collect()
        .await?;
        for (slot, bytes) in fetched.into_iter().flatten() {
            values[slot] = Some(bytes);
        }
        let mut out = Vec::with_capacity(ranges.len());
        let mut logical = 0u64;
        for range in ranges {
            self.counters
                .logical_requests
                .fetch_add(1, Ordering::Relaxed);
            if range.is_empty() {
                out.push(Bytes::new());
                continue;
            }
            let first = starts
                .binary_search(&(range.start / page_size * page_size))
                .map_err(|_| crate::error::Error::Corrupted {
                    path: self.meta.location.to_string(),
                    detail: "coalesced fine read lost a page".into(),
                })?;
            let value = |slot: usize| {
                values.get(slot).and_then(Option::as_ref).ok_or_else(|| {
                    crate::error::Error::Corrupted {
                        path: self.meta.location.to_string(),
                        detail: "coalesced fine read returned too few pages".into(),
                    }
                })
            };
            let page_start = starts[first];
            let bytes = if range.end <= page_start + page_size {
                let page = value(first)?;
                let from = (range.start - page_start) as usize;
                let to = (range.end - page_start) as usize;
                if to > page.len() {
                    return Err(crate::error::Error::Corrupted {
                        path: self.meta.location.to_string(),
                        detail: "coalesced fine page is short".into(),
                    });
                }
                page.slice(from..to)
            } else {
                let mut assembled = BytesMut::with_capacity((range.end - range.start) as usize);
                let mut slot = first;
                while slot < starts.len() && starts[slot] < range.end {
                    let page = value(slot)?;
                    let page_start = starts[slot];
                    let from = range.start.max(page_start) - page_start;
                    let to = range.end.min(page_start + page.len() as u64) - page_start;
                    assembled.extend_from_slice(&page[from as usize..to as usize]);
                    slot += 1;
                }
                assembled.freeze()
            };
            let bytes = self.validate_length(range.clone(), bytes)?;
            logical += bytes.len() as u64;
            out.push(bytes);
        }
        self.counters
            .logical_bytes
            .fetch_add(logical, Ordering::Relaxed);
        Ok(out)
    }

    /// One run of [`Self::read_fine_coalesced`]: every page of it through
    /// the cache's single-flight read, all misses served by one shared GET
    /// of `span`, issued at most once and only if some page still misses.
    async fn read_fine_run(
        &self,
        cache: &ImmutableRangeCache,
        path: &str,
        token: &str,
        span: Range<u64>,
        pages: Vec<(usize, Range<u64>)>,
        extents: Vec<Range<u64>>,
    ) -> crate::error::Result<Vec<(usize, Bytes)>> {
        // Checked before the run starts, never inside the shared fetch:
        // other readers awaiting these pages must not inherit it.
        check_read_interrupt()?;
        let wire = {
            let source = self.clone();
            let span = span.clone();
            let persist =
                (!extents.is_empty()).then(|| (cache.clone(), path.to_owned(), token.to_owned()));
            async move {
                let wire = source.small_read(span.clone()).await.map_err(Arc::new)?;
                if let Some((cache, path, token)) = persist {
                    persist_extents(&cache, &path, &token, &span, &wire, &extents);
                }
                Ok::<_, Arc<crate::error::Error>>(wire)
            }
            .boxed()
            .shared()
        };
        let slice = |bytes: &Bytes, page: &Range<u64>| {
            let start =
                usize::try_from(page.start - span.start).expect("validated range fits usize");
            let end = usize::try_from(page.end - span.start).expect("validated range fits usize");
            bytes.slice(start..end)
        };
        let span = &span;
        // The run is one GET however many of its pages miss: the first
        // page whose fetch runs is counted as the store fetch, the others
        // as joined (see `get_or_fetch_traced`).
        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reads = pages.into_iter().map(|(slot, page)| {
            let wire = wire.clone();
            let span_start = span.start;
            let slice = &slice;
            let started = started.clone();
            async move {
                let fetch_page = page.clone();
                let origin = fetch_origin();
                let fetch_origin = origin.clone();
                let fetched = cache
                    .get_or_fetch_traced(path, token, page.clone(), origin, move || async move {
                        if started.swap(true, Ordering::Relaxed) {
                            fetch_origin.store(FETCH_JOINED, Ordering::Release);
                        }
                        let bytes = wire.await?;
                        let start = usize::try_from(fetch_page.start - span_start)
                            .expect("validated range fits usize");
                        let end = usize::try_from(fetch_page.end - span_start)
                            .expect("validated range fits usize");
                        // A copy, so the cached page does not pin the run.
                        Ok::<_, Arc<crate::error::Error>>(Bytes::copy_from_slice(
                            &bytes[start..end],
                        ))
                    })
                    .await;
                match fetched {
                    Ok(bytes) => Ok((slot, bytes)),
                    Err(error) if error.is_local_failure() => {
                        tracing::warn!(
                            path = %self.meta.location,
                            start = page.start,
                            end = page.end,
                            error = %error,
                            "local range-cache failure in a coalesced fine read; reading the run"
                        );
                        let bytes = self.small_read(span.clone()).await?;
                        Ok((slot, slice(&bytes, &page)))
                    }
                    Err(error) => Err(pinned_range_cache_error(&self.meta.location, error)),
                }
            }
        });
        futures::future::try_join_all(reads).await
    }

    /// One authoritative GET of `range` on the small-read gate (the gate
    /// [`ReadGranularity::Fine`] misses take), counted as remote I/O.
    async fn small_read(&self, range: Range<u64>) -> crate::error::Result<Bytes> {
        if let Some(bytes) = self.fresh_read(&range) {
            return Ok(bytes);
        }
        let _permit = crate::statement_waits::acquire_gate(
            &self.small_remote_limit,
            crate::statement_waits::WaitKind::ObjectSmallGate,
        )
        .await
        .expect("pinned range semaphore is never closed");
        self.counters
            .remote_requests
            .fetch_add(1, Ordering::Relaxed);
        let options = self.generation.get_options(range.clone());
        let result = self.store.get_opts(&self.meta.location, options).await?;
        validate_get_result(
            &result,
            &self.meta.location,
            &self.generation,
            self.meta.size,
            &range,
        )
        .map_err(|error| pinned_range_cache_error(&self.meta.location, error))?;
        let bytes = result.bytes().await?;
        let bytes = self.validate_length(range, bytes)?;
        self.counters
            .remote_bytes
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        // 3.8: counted like every other ranged GET (3.7 left fine runs out
        // of `namidb_object_store_reads_total{path="range"}`).
        record_object_store_read(ObjectReadKind::Range, bytes.len());
        Ok(bytes)
    }

    /// Read `blocks` (sorted by offset, non-overlapping) with a few large
    /// GETs instead of one per block: neighbouring blocks are grouped into
    /// spans of about `span_bytes`, up to `parallel` spans are in flight, and
    /// each block is admitted to the range cache as the exact entry a later
    /// [`ReadGranularity::Block`] read of that range finds. Returns the blocks
    /// in input order. Blocks above the Block entry limit are returned but
    /// not admitted (a Block read of them is page-normalized).
    pub async fn prime_blocks(
        &self,
        blocks: &[Range<u64>],
        span_bytes: u64,
        parallel: usize,
    ) -> crate::error::Result<Vec<Bytes>> {
        // A gap larger than a small read would be wasted bytes, so it starts
        // a new span.
        self.prime_blocks_with_gap(blocks, span_bytes, 64 * 1024, parallel)
            .await
    }

    /// [`Self::prime_blocks`] reading through gaps of up to `max_gap` bytes
    /// between neighbouring blocks: on an object store one more round trip
    /// costs far more than a few hundred KiB of unused bytes in a span.
    pub async fn prime_blocks_with_gap(
        &self,
        blocks: &[Range<u64>],
        span_bytes: u64,
        max_gap: u64,
        parallel: usize,
    ) -> crate::error::Result<Vec<Bytes>> {
        self.prime_blocks_spans(blocks, span_bytes, max_gap, parallel, false, false)
            .await
    }

    /// [`Self::prime_blocks_with_gap`] that, on a hybrid (NVMe) cache, also
    /// keeps each span as one entry of its own and looks it up before
    /// reading the store. Small blocks stay in the memory tier only (see
    /// [`DISK_MIN_ENTRY_BYTES`]), so without this a restart reads them all
    /// again; a span is large enough for the device, so the same warm-up
    /// after a restart is a few local reads. Spans are capped at the largest
    /// entry the cache admits. On a memory-only cache this is
    /// [`Self::prime_blocks_with_gap`].
    pub async fn prime_blocks_persistent(
        &self,
        blocks: &[Range<u64>],
        span_bytes: u64,
        max_gap: u64,
        parallel: usize,
    ) -> crate::error::Result<Vec<Bytes>> {
        let (persist, span_bytes) = match &self.range_cache {
            Some(cache) if cache.is_hybrid() => (
                true,
                span_bytes.min(cache.config().disk_max_entry_bytes() as u64),
            ),
            _ => (false, span_bytes),
        };
        self.prime_blocks_spans(blocks, span_bytes, max_gap, parallel, persist, false)
            .await
    }

    /// `probed`: the caller already looked every block up in the cache
    /// (see [`Self::read_blocks_coalesced`]).
    async fn prime_blocks_spans(
        &self,
        blocks: &[Range<u64>],
        span_bytes: u64,
        max_gap: u64,
        parallel: usize,
        persist_spans: bool,
        probed: bool,
    ) -> crate::error::Result<Vec<Bytes>> {
        for block in blocks {
            self.validate_range(block)?;
        }
        if blocks.windows(2).any(|pair| pair[1].start < pair[0].end) {
            return Err(crate::error::Error::Corrupted {
                path: self.meta.location.to_string(),
                detail: "primed blocks must be sorted and must not overlap".into(),
            });
        }
        if let Some(cache) = self
            .range_cache
            .as_ref()
            .filter(|cache| cache.extents_enabled())
        {
            return self
                .prime_blocks_extents(cache, blocks, span_bytes, max_gap, parallel, probed)
                .await;
        }
        let groups = group_blocks(blocks, span_bytes, max_gap);
        let token = match &self.range_cache {
            Some(_) => Some(format!(
                "{}@{}",
                self.generation
                    .cache_token()
                    .map_err(|error| pinned_range_cache_error(&self.meta.location, error))?,
                cache_store_token(&self.store)
            )),
            None => None,
        };
        let path = self.meta.location.to_string();
        let spans: Vec<Vec<Bytes>> = stream::iter(groups)
            .map(|group| {
                let token = token.clone();
                let path = &path;
                async move {
                    let members = &blocks[group];
                    let span = members[0].start..members[members.len() - 1].end;
                    let cached_span = match (&self.range_cache, &token) {
                        (Some(cache), Some(token)) if persist_spans => cache
                            .get_span(path, token, span.clone())
                            .await
                            .ok()
                            .flatten()
                            .filter(|bytes| bytes.len() as u64 == span.end - span.start),
                        _ => None,
                    };
                    if cached_span.is_none() {
                        if let (Some(cache), Some(token)) = (&self.range_cache, &token) {
                            return self
                                .prime_span_cached(
                                    cache,
                                    path,
                                    token,
                                    members,
                                    span,
                                    persist_spans,
                                    Vec::new(),
                                )
                                .await;
                        }
                    }
                    let wire = match cached_span {
                        Some(bytes) => bytes,
                        None => {
                            let wire = self.direct_read(span.clone()).await?;
                            if let (Some(cache), Some(token)) = (&self.range_cache, &token) {
                                if persist_spans {
                                    cache.persist_span(path, token, span.clone(), wire.clone());
                                }
                            }
                            wire
                        }
                    };
                    let mut out = Vec::with_capacity(members.len());
                    for block in members {
                        let start = usize::try_from(block.start - span.start)
                            .expect("validated range fits usize");
                        let end = usize::try_from(block.end - span.start)
                            .expect("validated range fits usize");
                        let bytes = Bytes::copy_from_slice(&wire[start..end]);
                        if let (Some(cache), Some(token)) = (&self.range_cache, &token) {
                            if !block.is_empty() && block.end - block.start <= MAX_BLOCK_READ_BYTES
                            {
                                // An entry the cache refuses (admission) is
                                // only a later miss, never an error.
                                let _ = cache.insert(path, token, block.clone(), bytes.clone());
                            }
                        }
                        out.push(bytes);
                    }
                    Ok::<_, crate::error::Error>(out)
                }
            })
            .buffered(parallel.max(1))
            .try_collect()
            .await?;
        Ok(spans.into_iter().flatten().collect())
    }

    /// One span of [`Self::prime_blocks`] through the range cache. Every
    /// block goes through the cache's single-flight read, and the fetch
    /// behind each miss is one shared GET of the whole span, issued at most
    /// once and only if some block actually misses. A block the cache
    /// already holds (in RAM or on disk) costs nothing, and a block another
    /// caller is fetching (a query, or a concurrent warm-up of the same
    /// base) is awaited instead of read a second time. With `persist_span`
    /// the span is also kept as one entry of its own once it is read (see
    /// [`Self::prime_blocks_persistent`]), and each of `extents` (sub-ranges
    /// of `span`) is written to the device only (3.8). The span's GET is
    /// counted once as a store fetch; the other blocks that waited on it
    /// count as joined.
    #[allow(clippy::too_many_arguments)]
    async fn prime_span_cached(
        &self,
        cache: &ImmutableRangeCache,
        path: &str,
        token: &str,
        members: &[Range<u64>],
        span: Range<u64>,
        persist_span: bool,
        extents: Vec<Range<u64>>,
    ) -> crate::error::Result<Vec<Bytes>> {
        let wire = {
            let source = self.clone();
            let span = span.clone();
            let persist = (persist_span || !extents.is_empty())
                .then(|| (cache.clone(), path.to_owned(), token.to_owned()));
            async move {
                let wire = source.direct_read(span.clone()).await.map_err(Arc::new)?;
                if let Some((cache, path, token)) = persist {
                    persist_extents(&cache, &path, &token, &span, &wire, &extents);
                    if persist_span {
                        cache.persist_span(&path, &token, span, wire.clone());
                    }
                }
                Ok::<_, Arc<crate::error::Error>>(wire)
            }
            .boxed()
            .shared()
        };
        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let slice = |wire: &Bytes, block: &Range<u64>| {
            let start =
                usize::try_from(block.start - span.start).expect("validated range fits usize");
            let end = usize::try_from(block.end - span.start).expect("validated range fits usize");
            Bytes::copy_from_slice(&wire[start..end])
        };
        let span = &span;
        let slice = &slice;
        let reads = members.iter().map(|block| {
            let wire = wire.clone();
            let span_start = span.start;
            let started = started.clone();
            async move {
                if block.is_empty() || block.end - block.start > MAX_BLOCK_READ_BYTES {
                    let bytes = wire.await.map_err(|error| {
                        statement_interrupt_or(crate::error::Error::ObjectStore(
                            object_store::Error::Generic {
                                store: "pinned-object-range",
                                source: Box::new(error),
                            },
                        ))
                    })?;
                    return Ok(slice(&bytes, block));
                }
                let fetch_block = block.clone();
                let origin = fetch_origin();
                let fetch_origin = origin.clone();
                let fetched = cache
                    .get_or_fetch_traced(path, token, block.clone(), origin, move || async move {
                        if started.swap(true, Ordering::Relaxed) {
                            fetch_origin.store(FETCH_JOINED, Ordering::Release);
                        }
                        let bytes = wire.await?;
                        let start = usize::try_from(fetch_block.start - span_start)
                            .expect("validated range fits usize");
                        let end = usize::try_from(fetch_block.end - span_start)
                            .expect("validated range fits usize");
                        Ok::<_, Arc<crate::error::Error>>(Bytes::copy_from_slice(
                            &bytes[start..end],
                        ))
                    })
                    .await;
                match fetched {
                    Ok(bytes) => Ok(bytes),
                    Err(error) if error.is_local_failure() => {
                        tracing::warn!(
                            path = %self.meta.location,
                            start = block.start,
                            end = block.end,
                            error = %error,
                            "local range-cache failure while priming; reading the span"
                        );
                        let bytes = self.direct_read(span.clone()).await?;
                        Ok(slice(&bytes, block))
                    }
                    Err(error) => Err(pinned_range_cache_error(&self.meta.location, error)),
                }
            }
        });
        futures::future::try_join_all(reads).await
    }

    /// The cache token of this object's keys.
    fn range_token(&self) -> crate::error::Result<String> {
        Ok(format!(
            "{}@{}",
            self.generation
                .cache_token()
                .map_err(|error| pinned_range_cache_error(&self.meta.location, error))?,
            cache_store_token(&self.store)
        ))
    }

    /// 3.8 extents: the small `ranges` (none of them in RAM) that device
    /// extents hold, each extent read once however many ranges share it,
    /// and never admitted to the RAM tier. A range found is admitted to the
    /// RAM tier as its own entry and counted as a device hit. Returns the
    /// bytes per range (`None`: not extent-backed, or an extent missed) and
    /// the starts of the extents found.
    async fn ranges_from_extents(
        &self,
        cache: &ImmutableRangeCache,
        path: &str,
        token: &str,
        ranges: &[Range<u64>],
    ) -> (Vec<Option<Bytes>>, std::collections::HashSet<u64>) {
        let size = self.meta.size;
        let pairs: Vec<Option<ExtentPair>> = ranges
            .iter()
            .map(|range| cache.extents_for(range, size))
            .collect();
        let mut wanted: std::collections::BTreeMap<u64, Range<u64>> = Default::default();
        for (first, second) in pairs.iter().flatten() {
            wanted.insert(first.start, first.clone());
            if let Some(second) = second {
                wanted.insert(second.start, second.clone());
            }
        }
        if wanted.is_empty() {
            return (vec![None; ranges.len()], Default::default());
        }
        let found: std::collections::HashMap<u64, Bytes> = stream::iter(wanted.into_values())
            .map(|extent| async move {
                cache
                    .extent_lookup(path, token, &extent)
                    .await
                    .map(|bytes| (extent.start, bytes))
            })
            .buffer_unordered(EXTENT_LOOKUP_CONCURRENCY)
            .filter_map(|found| async move { found })
            .collect()
            .await;
        let served = ranges
            .iter()
            .zip(&pairs)
            .map(|(range, pair)| {
                let (first, second) = pair.as_ref()?;
                let mut spans = vec![(first.clone(), found.get(&first.start)?.clone())];
                if let Some(second) = second {
                    spans.push((second.clone(), found.get(&second.start)?.clone()));
                }
                let bytes = ImmutableRangeCache::slice_spans(&spans, range)?;
                // Refused by admission: only a later miss.
                let _ = cache.insert(path, token, range.clone(), bytes.clone());
                cache.record_source(Source::Disk);
                Some(bytes)
            })
            .collect();
        (served, found.into_keys().collect())
    }

    /// The extents to write for small `ranges` about to be read from the
    /// store (those not in `found`), and `span` widened to cover them (at
    /// most one extent on each side).
    fn extents_to_persist(
        &self,
        cache: &ImmutableRangeCache,
        ranges: &[Range<u64>],
        found: &std::collections::HashSet<u64>,
        span: Range<u64>,
    ) -> (Range<u64>, Vec<Range<u64>>) {
        let mut extents: Vec<Range<u64>> = Vec::new();
        for (first, second) in ranges
            .iter()
            .filter_map(|range| cache.extents_for(range, self.meta.size))
        {
            for extent in std::iter::once(first).chain(second) {
                if !found.contains(&extent.start) && extents.last() != Some(&extent) {
                    extents.push(extent);
                }
            }
        }
        extents.sort_by_key(|extent| extent.start);
        extents.dedup();
        let start = extents
            .first()
            .map_or(span.start, |e| e.start.min(span.start));
        let end = extents.last().map_or(span.end, |e| e.end.max(span.end));
        (start..end, extents)
    }

    /// [`Self::prime_blocks_spans`] on a cache with device extents (3.8):
    /// blocks found in RAM (unless `probed`) or in their extents on the
    /// device cost no store read; the rest are read in spans as before,
    /// each span widened to the extents of its small blocks, which are
    /// written to the device only. No whole-span entry is kept: the extents
    /// are what a warm-up after a restart finds.
    async fn prime_blocks_extents(
        &self,
        cache: &ImmutableRangeCache,
        blocks: &[Range<u64>],
        span_bytes: u64,
        max_gap: u64,
        parallel: usize,
        probed: bool,
    ) -> crate::error::Result<Vec<Bytes>> {
        let token = self.range_token()?;
        let path = self.meta.location.to_string();
        let (path, token) = (path.as_str(), token.as_str());
        let cacheable = |block: &Range<u64>| {
            !block.is_empty() && block.end - block.start <= MAX_BLOCK_READ_BYTES
        };
        let mut values: Vec<Option<Bytes>> = vec![None; blocks.len()];
        if !probed {
            // A local cache failure is only a miss here; the read below
            // counts every miss once.
            values = stream::iter(blocks.iter().cloned())
                .map(|block: Range<u64>| async move {
                    if !cacheable(&block) {
                        return None;
                    }
                    match cache.probe(path, token, block.clone()).await {
                        Ok(Some(bytes)) if bytes.len() as u64 == block.end - block.start => {
                            Some(bytes)
                        }
                        _ => None,
                    }
                })
                .buffered(coalesced_probe_concurrency())
                .collect()
                .await;
        }
        let missing: Vec<usize> = (0..blocks.len())
            .filter(|index| values[*index].is_none() && cacheable(&blocks[*index]))
            .collect();
        let ranges: Vec<Range<u64>> = missing.iter().map(|index| blocks[*index].clone()).collect();
        let (served, found) = self.ranges_from_extents(cache, path, token, &ranges).await;
        for (index, bytes) in missing.iter().zip(served) {
            if bytes.is_some() {
                values[*index] = bytes;
            }
        }
        let rest: Vec<usize> = (0..blocks.len())
            .filter(|index| values[*index].is_none())
            .collect();
        if rest.is_empty() {
            return Ok(values
                .into_iter()
                .map(|value| value.expect("filled"))
                .collect());
        }
        let rest_blocks: Vec<Range<u64>> =
            rest.iter().map(|index| blocks[*index].clone()).collect();
        let groups = group_blocks(&rest_blocks, span_bytes, max_gap);
        let rest_blocks = &rest_blocks;
        let found = &found;
        let fetched: Vec<Vec<Bytes>> = stream::iter(groups)
            .map(|group| async move {
                let members = &rest_blocks[group];
                let span = members[0].start..members[members.len() - 1].end;
                let (span, extents) = self.extents_to_persist(cache, members, found, span);
                self.prime_span_cached(cache, path, token, members, span, false, extents)
                    .await
            })
            .buffered(parallel.max(1))
            .try_collect()
            .await?;
        for (index, bytes) in rest.into_iter().zip(fetched.into_iter().flatten()) {
            values[index] = Some(bytes);
        }
        values
            .into_iter()
            .map(|value| {
                value.ok_or_else(|| crate::error::Error::Corrupted {
                    path: self.meta.location.to_string(),
                    detail: "primed block read returned too few blocks".into(),
                })
            })
            .collect()
    }

    /// Many small blocks of this object, in any order and possibly repeated:
    /// blocks already cached (as exact Block entries) are served from the
    /// cache, the rest are fetched as spans of up to 8 MiB that read through
    /// gaps of up to 512 KiB, many spans in flight, and admitted. Returns the
    /// blocks in input order.
    pub async fn read_blocks_coalesced(
        &self,
        blocks: &[Range<u64>],
    ) -> crate::error::Result<Vec<Bytes>> {
        self.read_blocks_coalesced_with(blocks, false).await
    }

    /// [`Self::read_blocks_coalesced`] for an open-time warm-up: the spans
    /// it reads are kept on a hybrid cache's device too (see
    /// [`Self::prime_blocks_persistent`]), so a restart re-warms locally.
    pub async fn read_blocks_warm(
        &self,
        blocks: &[Range<u64>],
    ) -> crate::error::Result<Vec<Bytes>> {
        self.read_blocks_coalesced_with(blocks, true).await
    }

    async fn read_blocks_coalesced_with(
        &self,
        blocks: &[Range<u64>],
        persist_spans: bool,
    ) -> crate::error::Result<Vec<Bytes>> {
        for block in blocks {
            self.validate_range(block)?;
        }
        let mut unique: Vec<Range<u64>> = blocks.to_vec();
        unique.sort_by_key(|range| (range.start, range.end));
        unique.dedup();
        if unique.windows(2).any(|pair| pair[1].start < pair[0].end) {
            // Overlapping requests are not a block layout; read them as is.
            return self.read_ranges(blocks).await;
        }
        let mut values: Vec<Option<Bytes>> = vec![None; unique.len()];
        if let Some(cache) = &self.range_cache {
            let token = format!(
                "{}@{}",
                self.generation
                    .cache_token()
                    .map_err(|error| pinned_range_cache_error(&self.meta.location, error))?,
                cache_store_token(&self.store)
            );
            let path = self.meta.location.to_string();
            // On a hybrid cache a lookup of a device-sized block that is not
            // in RAM is a device read; several run at once instead of one
            // after another. Order is kept, so results are the same.
            let (path, token) = (&path, &token);
            // Owned ranges: a closure over `&Range` trips the higher-ranked
            // `Send` check of the `async_trait` callers.
            let found: Vec<Option<Bytes>> = stream::iter(unique.iter().cloned())
                .map(|block: Range<u64>| async move {
                    if block.is_empty() || block.end - block.start > MAX_BLOCK_READ_BYTES {
                        return None;
                    }
                    // A local cache failure is only a miss here. A miss is
                    // counted once, by the read below (3.8; 3.7 counted it
                    // here and again when the block was fetched).
                    match cache.probe(path, token, block.clone()).await {
                        Ok(Some(bytes)) if bytes.len() as u64 == block.end - block.start => {
                            Some(bytes)
                        }
                        _ => None,
                    }
                })
                .buffered(coalesced_probe_concurrency())
                .collect()
                .await;
            for (slot, bytes) in values.iter_mut().zip(found) {
                if bytes.is_some() {
                    self.counters
                        .logical_requests
                        .fetch_add(1, Ordering::Relaxed);
                    *slot = bytes;
                }
            }
        }
        let missing = unique
            .iter()
            .zip(&values)
            .filter(|(_, value)| value.is_none())
            .map(|(block, _)| block.clone())
            .collect::<Vec<_>>();
        if !missing.is_empty() {
            let (persist, span_bytes) = match &self.range_cache {
                Some(cache) if persist_spans && cache.is_hybrid() => (
                    true,
                    COALESCED_SPAN_BYTES.min(cache.config().disk_max_entry_bytes() as u64),
                ),
                _ => (false, COALESCED_SPAN_BYTES),
            };
            let fetched = self
                .prime_blocks_spans(
                    &missing,
                    span_bytes,
                    COALESCED_MAX_GAP_BYTES,
                    MAX_PINNED_OBJECT_SMALL_READS,
                    persist,
                    self.range_cache.is_some(),
                )
                .await?;
            let mut fetched = fetched.into_iter();
            for slot in values.iter_mut().filter(|value| value.is_none()) {
                *slot = fetched.next();
            }
        }
        blocks
            .iter()
            .map(|block| {
                let index = unique
                    .binary_search_by(|probe| {
                        (probe.start, probe.end).cmp(&(block.start, block.end))
                    })
                    .map_err(|_| crate::error::Error::Corrupted {
                        path: self.meta.location.to_string(),
                        detail: "coalesced block read lost a range".into(),
                    })?;
                values[index]
                    .clone()
                    .ok_or_else(|| crate::error::Error::Corrupted {
                        path: self.meta.location.to_string(),
                        detail: "coalesced block read returned too few blocks".into(),
                    })
            })
            .collect()
    }

    fn validate_range(&self, range: &Range<u64>) -> crate::error::Result<()> {
        if range.start > range.end || range.end > self.meta.size {
            return Err(crate::error::Error::Corrupted {
                path: self.meta.location.to_string(),
                detail: format!(
                    "requested range {}..{} is outside pinned object size {}",
                    range.start, range.end, self.meta.size
                ),
            });
        }
        usize::try_from(range.end - range.start).map_err(|_| crate::error::Error::Corrupted {
            path: self.meta.location.to_string(),
            detail: format!(
                "requested range length {} does not fit this platform",
                range.end - range.start
            ),
        })?;
        Ok(())
    }

    /// 3.6 r4-uniq: `range` from the body of an object this process just
    /// uploaded (see [`crate::fresh_objects`]).
    fn fresh_read(&self, range: &Range<u64>) -> Option<Bytes> {
        crate::fresh_objects::read(
            &self.store,
            &self.meta.location,
            &self.generation,
            self.meta.size,
            range,
        )
    }

    async fn direct_read(&self, range: Range<u64>) -> crate::error::Result<Bytes> {
        if let Some(bytes) = self.fresh_read(&range) {
            return Ok(bytes);
        }
        let _permit = crate::statement_waits::acquire_gate(
            &self.remote_limit,
            crate::statement_waits::WaitKind::ObjectRangeGate,
        )
        .await
        .expect("pinned range semaphore is never closed");
        self.counters
            .remote_requests
            .fetch_add(1, Ordering::Relaxed);
        let options = self.generation.get_options(range.clone());
        let result = self
            .store
            .get_opts(&self.meta.location, options)
            .await
            .map_err(|error| statement_interrupt_or(error.into()))?;
        validate_get_result(
            &result,
            &self.meta.location,
            &self.generation,
            self.meta.size,
            &range,
        )
        .map_err(|error| pinned_range_cache_error(&self.meta.location, error))?;
        let bytes = result.bytes().await?;
        let bytes = self.validate_length(range, bytes)?;
        self.counters
            .remote_bytes
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        record_object_store_read(ObjectReadKind::Range, bytes.len());
        Ok(bytes)
    }

    fn validate_length(&self, range: Range<u64>, bytes: Bytes) -> crate::error::Result<Bytes> {
        let expected = usize::try_from(range.end - range.start)
            .expect("source range validation checked usize");
        if bytes.len() != expected {
            return Err(crate::error::Error::Corrupted {
                path: self.meta.location.to_string(),
                detail: format!(
                    "range {}..{} returned {} bytes, expected {expected}",
                    range.start,
                    range.end,
                    bytes.len()
                ),
            });
        }
        Ok(bytes)
    }
}

/// Group sorted, non-overlapping `blocks` into spans: a gap above `max_gap`
/// or a span above `span_bytes` starts a new one. Returns index ranges.
fn group_blocks(blocks: &[Range<u64>], span_bytes: u64, max_gap: u64) -> Vec<Range<usize>> {
    let mut groups: Vec<Range<usize>> = Vec::new();
    let mut start = 0usize;
    for index in 1..=blocks.len() {
        let split = index == blocks.len()
            || blocks[index].start.saturating_sub(blocks[index - 1].end) > max_gap
            || blocks[index].end - blocks[start].start > span_bytes.max(1);
        if split {
            if start < index {
                groups.push(start..index);
            }
            start = index;
        }
    }
    groups
}

/// Write each of `extents` (sub-ranges of `span`, whose bytes are `wire`)
/// to the device only. A refusal (admission, a full queue) is only a later
/// miss.
fn persist_extents(
    cache: &ImmutableRangeCache,
    path: &str,
    token: &str,
    span: &Range<u64>,
    wire: &Bytes,
    extents: &[Range<u64>],
) {
    for extent in extents {
        if extent.start < span.start || extent.end > span.end {
            continue;
        }
        let start = (extent.start - span.start) as usize;
        let end = (extent.end - span.start) as usize;
        if end > wire.len() {
            continue;
        }
        let _ = cache.insert_disk_only(path, token, extent.clone(), wire.slice(start..end));
    }
}

/// Device extents [`PinnedObjectRangeSource::ranges_from_extents`] reads at
/// once.
const EXTENT_LOOKUP_CONCURRENCY: usize = 64;

/// Cached-block lookups [`PinnedObjectRangeSource::read_blocks_coalesced`]
/// keeps in flight (`NAMIDB_RANGE_CACHE_PROBE_CONCURRENCY`, default 16; `1`
/// is the 3.5.4 one-at-a-time probe). Sampled once.
fn coalesced_probe_concurrency() -> usize {
    static CONCURRENCY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CONCURRENCY.get_or_init(
        || match optional_usize_env("NAMIDB_RANGE_CACHE_PROBE_CONCURRENCY") {
            Ok(Some(value)) => value.clamp(1, 256),
            Ok(None) => DEFAULT_COALESCED_PROBE_CONCURRENCY,
            Err(error) => {
                tracing::warn!(%error, "ignoring malformed NAMIDB_RANGE_CACHE_PROBE_CONCURRENCY");
                DEFAULT_COALESCED_PROBE_CONCURRENCY
            }
        },
    )
}

const DEFAULT_COALESCED_PROBE_CONCURRENCY: usize = 16;

async fn resolved_shared_range_cache(
    meta: &ObjectMeta,
) -> crate::error::Result<Option<ImmutableRangeCache>> {
    match shared_range_cache().await {
        Ok(cache) => Ok(cache),
        Err(error) if error.is_local_failure() => {
            tracing::warn!(
                path = %meta.location,
                error = %error,
                "shared range cache unavailable; using pinned authoritative ranges"
            );
            Ok(None)
        }
        Err(error) => Err(pinned_range_cache_error(&meta.location, error)),
    }
}

/// Await a range-cache read-through, but give up when the statement in
/// scope is interrupted (deadline, cancel, memory limit) while it is still
/// pending. The fetch itself runs on the cache's own task, where the
/// statement's scope is not visible, so a waiter queued behind a busy
/// object store would otherwise outlive its deadline. A dropped waiter
/// leaves the shared fetch running: it completes for the other waiters and
/// fills the cache. A read that is ready at once is never interrupted.
async fn interruptible<T>(
    read: impl std::future::Future<Output = Result<T, RangeCacheError>>,
) -> Result<T, RangeCacheError> {
    if !crate::cancel::guarded() || !interruptible_reads_enabled() {
        return read.await;
    }
    tokio::pin!(read);
    loop {
        tokio::select! {
            biased;
            result = &mut read => return result,
            () = tokio::time::sleep(INTERRUPT_POLL) => {}
        }
        if let Some(interrupt) = crate::cancel::interrupted() {
            return Err(RangeCacheError::Fetch(anyhow::Error::new(
                object_store::Error::Generic {
                    store: "namidb-store-limit",
                    source: Box::new(crate::store_limit::LimitWaitInterrupted {
                        class: crate::store_limit::StoreClass::Read,
                        interrupt,
                    }),
                },
            )));
        }
    }
}

/// How often a pending read-through re-checks its statement's interrupt.
const INTERRUPT_POLL: std::time::Duration = std::time::Duration::from_millis(50);

/// `NAMIDB_RANGE_CACHE_INTERRUPTIBLE_READS=0` waits for every read-through
/// whatever the statement's deadline, as 3.5.4 did.
fn interruptible_reads_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("NAMIDB_RANGE_CACHE_INTERRUPTIBLE_READS")
            .map(|value| !matches!(value.trim(), "0" | "false" | "off" | "no"))
            .unwrap_or(true)
    })
}

/// A read that stopped waiting for an object-store slot because its
/// statement was interrupted reports the interrupt itself (a timeout, a
/// cancel), not an object-store failure.
fn statement_interrupt_or(error: crate::error::Error) -> crate::error::Error {
    match crate::store_limit::interrupt_in_chain(&error) {
        Some(interrupt) => interrupt_error(interrupt),
        None => error,
    }
}

pub(crate) fn interrupt_error(interrupt: crate::cancel::Interrupt) -> crate::error::Error {
    match interrupt {
        crate::cancel::Interrupt::Timeout => crate::error::Error::Timeout,
        crate::cancel::Interrupt::Cancelled => crate::error::Error::Cancelled,
        crate::cancel::Interrupt::MemoryLimit => crate::error::Error::MemoryLimit,
    }
}

/// The storage error of a failed pinned range read. A read that stopped
/// waiting because its statement was interrupted is that interrupt, on every
/// read path (ranges, coalesced blocks, warm-up spans), so the caller answers
/// with a timeout or a cancel rather than a store failure.
fn pinned_range_cache_error(location: &ObjectPath, error: RangeCacheError) -> crate::error::Error {
    if let Some(interrupt) = crate::store_limit::interrupt_in_chain(&error) {
        return interrupt_error(interrupt);
    }
    if error.is_response_validation_failure() {
        return crate::error::Error::Corrupted {
            path: location.to_string(),
            detail: error.to_string(),
        };
    }
    crate::error::Error::ObjectStore(object_store::Error::Generic {
        store: "pinned-object-range",
        source: Box::new(error),
    })
}

/// A process-unique id per live `Arc<dyn ObjectStore>` instance, ABA-safe: a
/// recycled allocation address gets a fresh id because the stored `Weak` no
/// longer upgrades to the same instance. One store per process (production)
/// resolves to one id forever, so page sharing is unaffected.
/// The store scope of a range-cache key. A persisted disk tier is only
/// useful after a restart if the next process computes the same keys, so a
/// store backed by durable storage is identified by what it addresses (its
/// `Display`: backend, bucket or root, and any wrapper around them), never by
/// a per-process counter. Any other store (`InMemory`, whose e_tags are
/// per-instance counters, or a wrapper that does not show its backend) keeps
/// a per-instance scope.
pub(crate) fn cache_store_token(store: &Arc<dyn ObjectStore>) -> String {
    const DURABLE_BACKENDS: [&str; 5] = [
        "AmazonS3",
        "LocalFileSystem",
        "GoogleCloudStorage",
        "MicrosoftAzure",
        "HttpStore",
    ];
    let identity = store.to_string();
    if identity.contains("InMemory")
        || !DURABLE_BACKENDS
            .iter()
            .any(|backend| identity.contains(backend))
    {
        return format!("st{:x}", store_instance_token(store));
    }
    format!("sd{:016x}", xxhash_rust::xxh3::xxh3_64(identity.as_bytes()))
}

pub(crate) fn store_instance_token(store: &Arc<dyn ObjectStore>) -> u64 {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock, Weak};

    type StoreTokenMap = HashMap<usize, (u64, Weak<dyn ObjectStore>)>;
    static TOKENS: OnceLock<Mutex<StoreTokenMap>> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(1);

    let pointer = Arc::as_ptr(store) as *const () as usize;
    let mut map = TOKENS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((id, weak)) = map.get(&pointer) {
        if weak.upgrade().is_some_and(|live| Arc::ptr_eq(&live, store)) {
            return *id;
        }
    }
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    map.insert(pointer, (id, Arc::downgrade(store)));
    id
}

/// Default ceiling on [`head_create_only`]'s process-wide entries. One entry
/// is an `ObjectMeta` (path, size, ETag, version), about 200-300 bytes, so the
/// default retains at most a few MiB.
const DEFAULT_CREATE_ONLY_HEAD_CACHE_MAX_ENTRIES: usize = 16_384;
const CREATE_ONLY_HEAD_CACHE_MAX_ENTRIES_ENV: &str = "NAMIDB_CREATE_ONLY_HEAD_CACHE_MAX_ENTRIES";

type HeadKey = (u64, String);

#[derive(Default)]
struct CreateOnlyHeads {
    entries: std::collections::HashMap<HeadKey, ObjectMeta>,
    /// Insertion order for FIFO eviction; may hold keys already removed.
    order: std::collections::VecDeque<HeadKey>,
}

static CREATE_ONLY_HEADS: std::sync::OnceLock<std::sync::Mutex<CreateOnlyHeads>> =
    std::sync::OnceLock::new();

fn create_only_heads() -> std::sync::MutexGuard<'static, CreateOnlyHeads> {
    CREATE_ONLY_HEADS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Whether [`head_create_only`] holds a stat of `location` for `store`.
#[cfg(all(test, any(feature = "vector-index", feature = "text-index")))]
pub(crate) fn create_only_head_cached(store: &Arc<dyn ObjectStore>, location: &ObjectPath) -> bool {
    let key: HeadKey = (store_instance_token(store), location.as_ref().to_string());
    create_only_heads().entries.contains_key(&key)
}

static CREATE_ONLY_HEADS_OFF: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Test hook: stop reusing create-only HEADs in this process, so a test that
/// counts HEADs (one per search probe) sees every probe.
#[doc(hidden)]
pub fn disable_create_only_head_cache_for_tests() {
    CREATE_ONLY_HEADS_OFF.store(true, Ordering::Relaxed);
}

fn create_only_head_cache_max_entries() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var(CREATE_ONLY_HEAD_CACHE_MAX_ENTRIES_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_CREATE_ONLY_HEAD_CACHE_MAX_ENTRIES)
    })
}

/// HEAD a NamiDB create-only object (an SST body or sidecar under a fresh
/// UUID name), reusing an earlier answer for the same store instance and
/// path.
///
/// Such an object never changes while it exists, so its size and generation
/// token are fixed. Before this cache every published snapshot (one per
/// commit) re-issued a HEAD for each sidecar it probed, which on a remote
/// store put a round trip per SST on every write and every read (#212).
/// Entries are keyed by the store instance, bounded by
/// `NAMIDB_CREATE_ONLY_HEAD_CACHE_MAX_ENTRIES` (default 16384; `0` disables
/// the cache) with FIFO eviction, dropped for a namespace by
/// [`forget_create_only_heads_with_prefix`], and dropped for one object by
/// any failed read through a source opened from it. Mutable objects
/// (manifest pointers, `current.json`, pin leases) must never use this.
pub(crate) async fn head_create_only(
    store: &Arc<dyn ObjectStore>,
    location: &ObjectPath,
) -> object_store::Result<ObjectMeta> {
    let max_entries = create_only_head_cache_max_entries();
    if max_entries == 0 || CREATE_ONLY_HEADS_OFF.load(Ordering::Relaxed) {
        return store.head(location).await;
    }
    let key: HeadKey = (store_instance_token(store), location.as_ref().to_string());
    if let Some(meta) = create_only_heads().entries.get(&key) {
        return Ok(meta.clone());
    }
    let meta = store.head(location).await?;
    if meta.location == *location {
        let mut heads = create_only_heads();
        if heads.entries.insert(key.clone(), meta.clone()).is_none() {
            heads.order.push_back(key);
        }
        while heads.entries.len() > max_entries {
            let Some(oldest) = heads.order.pop_front() else {
                break;
            };
            heads.entries.remove(&oldest);
        }
        // Keys removed by `forget_*` linger in `order`; compact it before it
        // can grow past twice the live set.
        if heads.order.len() > max_entries.saturating_mul(2) {
            let CreateOnlyHeads { entries, order } = &mut *heads;
            order.retain(|key| entries.contains_key(key));
        }
    }
    Ok(meta)
}

/// 3.6 r4-uniq: record the HEAD an uploader just made of an object it
/// created (see [`head_create_only`]), so the first reader of the new object
/// does not repeat it. Off with `NAMIDB_FRESH_OBJECT_CACHE_BYTES=0`.
pub(crate) fn note_create_only_head(store: &Arc<dyn ObjectStore>, meta: &ObjectMeta) {
    let max_entries = create_only_head_cache_max_entries();
    if max_entries == 0
        || CREATE_ONLY_HEADS_OFF.load(Ordering::Relaxed)
        || !crate::fresh_objects::enabled()
    {
        return;
    }
    let key: HeadKey = (
        store_instance_token(store),
        meta.location.as_ref().to_string(),
    );
    let mut heads = create_only_heads();
    if heads.entries.insert(key.clone(), meta.clone()).is_none() {
        heads.order.push_back(key);
    }
    while heads.entries.len() > max_entries {
        let Some(oldest) = heads.order.pop_front() else {
            break;
        };
        heads.entries.remove(&oldest);
    }
    if heads.order.len() > max_entries.saturating_mul(2) {
        let CreateOnlyHeads { entries, order } = &mut *heads;
        order.retain(|key| entries.contains_key(key));
    }
}

/// Drop the cached HEAD of one object (see [`head_create_only`]).
pub(crate) fn forget_create_only_head(store: &Arc<dyn ObjectStore>, location: &ObjectPath) {
    // 3.6 r4-uniq: the body this process uploaded goes with its HEAD.
    crate::fresh_objects::forget(store, location);
    let Some(heads) = CREATE_ONLY_HEADS.get() else {
        return;
    };
    let key: HeadKey = (store_instance_token(store), location.as_ref().to_string());
    heads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entries
        .remove(&key);
}

/// Drop every cached HEAD whose path starts with `prefix` (a namespace
/// prefix), in every store instance.
pub(crate) fn forget_create_only_heads_with_prefix(prefix: &str) {
    crate::fresh_objects::forget_prefix(prefix); // 3.6 r4-uniq
    let Some(heads) = CREATE_ONLY_HEADS.get() else {
        return;
    };
    let mut heads = heads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let CreateOnlyHeads { entries, order } = &mut *heads;
    entries.retain(|(_, path), _| !path.starts_with(prefix));
    order.retain(|key| entries.contains_key(key));
}

/// Number of HEAD answers [`head_create_only`] currently retains.
#[doc(hidden)]
pub fn create_only_head_cache_len() -> usize {
    CREATE_ONLY_HEADS.get().map_or(0, |heads| {
        heads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    })
}

/// Store instances (by [`store_instance_token`]) whose object paths are all
/// create-only. Tokens are process-unique and never reused, so an entry that
/// outlives its store can never match a later instance; the set grows by one
/// `u64` per marked store and needs no reclamation.
static IMMUTABLE_PATH_STORE_TOKENS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashSet<u64>>,
> = std::sync::OnceLock::new();

/// Declare that every object path in `store` is create-only: written once
/// under a fresh name (tmp + atomic rename, PUT-if-absent) and never modified
/// in place. [`PinnedObjectRangeSource::from_create_only_meta`] then pins
/// reads on the immutable path instead of the backend generation token. That
/// keeps reads working where the token is a stat: `LocalFileSystem` ETags are
/// `{inode:x}-{mtime:x}-{size:x}`, and FUSE-backed bind mounts (macOS Docker
/// Desktop gRPC-FUSE) churn the synthetic inode under an unmodified file, so
/// an `If-Match` pin fails healthy reads. The shared range cache stays on for
/// marked stores — its keys are already scoped per store instance.
pub fn mark_store_paths_immutable(store: &Arc<dyn ObjectStore>) {
    let token = store_instance_token(store);
    IMMUTABLE_PATH_STORE_TOKENS
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(token);
}

fn store_paths_marked_immutable(store: &Arc<dyn ObjectStore>) -> bool {
    let Some(tokens) = IMMUTABLE_PATH_STORE_TOKENS.get() else {
        return false;
    };
    let token = store_instance_token(store);
    tokens
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&token)
}

/// `NAMIDB_LOCAL_ETAG_PIN=1|true` makes marked stores keep pinning the
/// backend generation token (`If-Match` on the stat-derived local ETag), the
/// behavior before stores could be marked create-only. Escape hatch only;
/// sampled at every source open so no restart is needed to flip it.
fn local_etag_pin_forced() -> bool {
    std::env::var("NAMIDB_LOCAL_ETAG_PIN").is_ok_and(|value| {
        let value = value.trim();
        value == "1" || value.eq_ignore_ascii_case("true")
    })
}

/// What an object-store read fetched, for [`object_store_read_totals`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectReadKind {
    /// A whole SST body, read into the RAM SST cache; never on the range
    /// cache or its device.
    Body,
    /// A pinned byte range (range-cache misses and direct ranged reads).
    Range,
}

static OBJECT_READ_TOTALS: [[AtomicU64; 2]; 2] = [
    [AtomicU64::new(0), AtomicU64::new(0)],
    [AtomicU64::new(0), AtomicU64::new(0)],
];

/// Count one completed object-store read of `bytes` payload bytes.
pub fn record_object_store_read(kind: ObjectReadKind, bytes: usize) {
    let totals = &OBJECT_READ_TOTALS[kind as usize];
    totals[0].fetch_add(1, Ordering::Relaxed);
    totals[1].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// Process-wide (requests, payload bytes) of object-store reads of `kind`:
/// how much of the object-store traffic the range cache (and its device)
/// can see at all.
pub fn object_store_read_totals(kind: ObjectReadKind) -> (u64, u64) {
    let totals = &OBJECT_READ_TOTALS[kind as usize];
    (
        totals[0].load(Ordering::Relaxed),
        totals[1].load(Ordering::Relaxed),
    )
}

static SHARED_RANGE_CACHE: tokio::sync::OnceCell<Option<ImmutableRangeCache>> =
    tokio::sync::OnceCell::const_new();

/// Set when the shared cache could not open as configured and runs from RAM
/// only (or not at all) instead.
static SHARED_RANGE_CACHE_DEGRADED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// `NAMIDB_NVME_CACHE_DEGRADE` (default on): a range-cache configuration or
/// device that cannot open degrades to a RAM-only cache instead of failing
/// every ranged read, and an NVMe capacity the RAM budget cannot index is
/// lowered. `0` restores the 3.5.4 behaviour (both are errors).
fn degrade_to_memory_enabled() -> bool {
    match optional_switch_env("NAMIDB_NVME_CACHE_DEGRADE") {
        Ok(value) => value.unwrap_or(true),
        Err(error) => {
            tracing::warn!(%error, "ignoring malformed NAMIDB_NVME_CACHE_DEGRADE");
            true
        }
    }
}

/// Tests hold a deferred open's recovery until they release it.
#[cfg(test)]
pub(crate) static DEFERRED_OPEN_HELD: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
pub(crate) static DEFERRED_OPEN_RELEASE: tokio::sync::Notify = tokio::sync::Notify::const_new();

#[cfg(test)]
async fn deferred_open_hold() {
    loop {
        let released = DEFERRED_OPEN_RELEASE.notified();
        if !DEFERRED_OPEN_HELD.load(Ordering::SeqCst) {
            return;
        }
        released.await;
    }
}

/// `NAMIDB_NVME_CACHE_DEFER_OPEN` (default on): the shared cache's device is
/// recovered in the background while reads go to the object store
/// ([`ImmutableRangeCache::open_deferred`]); `0` makes the first reads wait
/// for the recovery, as 3.6.0 did.
fn defer_open_enabled() -> bool {
    match optional_switch_env("NAMIDB_NVME_CACHE_DEFER_OPEN") {
        Ok(value) => value.unwrap_or(true),
        Err(error) => {
            tracing::warn!(%error, "ignoring malformed NAMIDB_NVME_CACHE_DEFER_OPEN");
            true
        }
    }
}

fn mark_shared_range_cache_degraded(_: &RangeCacheError) {
    SHARED_RANGE_CACHE_DEGRADED.store(true, Ordering::Relaxed);
}

/// Lazily open the process-wide immutable range cache.
///
/// No environment configuration yields `Ok(None)`. Configuration is sampled
/// once, matching the other shared cache tiers. A configuration or device
/// that cannot open degrades to a RAM-only cache of the same budget (see
/// `NAMIDB_NVME_CACHE_DEGRADE`): the cache is reconstructible, reads never
/// fail for it, and the outcome is kept so later reads do not retry the
/// device open.
pub async fn shared_range_cache() -> Result<Option<ImmutableRangeCache>, RangeCacheError> {
    SHARED_RANGE_CACHE
        .get_or_try_init(|| async {
            if !degrade_to_memory_enabled() {
                let Some(config) = RangeCacheConfig::from_env()? else {
                    return Ok(None);
                };
                return ImmutableRangeCache::open(config).await.map(Some);
            }
            let ram_budget_bytes = shared_cache_capacities().range_page_capacity_bytes();
            let (cache, degraded) = open_or_degrade(
                RangeCacheConfig::from_env(),
                ram_budget_bytes,
                defer_open_enabled(),
            )
            .await;
            if degraded {
                SHARED_RANGE_CACHE_DEGRADED.store(true, Ordering::Relaxed);
            }
            Ok(cache)
        })
        .await
        .cloned()
}

/// Whether the shared cache runs degraded (see [`shared_range_cache`]).
pub fn shared_range_cache_degraded() -> bool {
    SHARED_RANGE_CACHE_DEGRADED.load(Ordering::Relaxed)
}

/// Open `resolved`, or a RAM-only cache of `ram_budget_bytes` when it is a
/// configuration error or fails to open. Returns the cache and whether it
/// degraded.
///
/// With `defer`, a hybrid configuration opens with
/// [`ImmutableRangeCache::open_deferred`]: a device that fails to open is
/// then found in the background and sets the degraded flag there.
async fn open_or_degrade(
    resolved: Result<Option<RangeCacheConfig>, RangeCacheError>,
    ram_budget_bytes: usize,
    defer: bool,
) -> (Option<ImmutableRangeCache>, bool) {
    match resolved {
        Ok(None) => return (None, false),
        Ok(Some(config)) => {
            let path = config.disk_path.clone();
            if config.is_hybrid() && defer {
                match ImmutableRangeCache::open_deferred(
                    config.clone(),
                    mark_shared_range_cache_degraded,
                ) {
                    Ok(cache) => return (Some(cache), false),
                    Err(error) => {
                        tracing::error!(
                            path = ?path,
                            %error,
                            ram_budget_bytes,
                            "range cache did not open as configured; serving it from RAM only"
                        );
                        return open_memory_fallback(ram_budget_bytes).await;
                    }
                }
            }
            match ImmutableRangeCache::open(config).await {
                Ok(cache) => return (Some(cache), false),
                Err(error) => {
                    tracing::error!(
                        path = ?path,
                        %error,
                        ram_budget_bytes,
                        "range cache did not open as configured; serving it from RAM only"
                    );
                }
            }
        }
        Err(error) => {
            tracing::error!(
                %error,
                ram_budget_bytes,
                "invalid range-cache configuration; serving it from RAM only"
            );
        }
    }
    open_memory_fallback(ram_budget_bytes).await
}

async fn open_memory_fallback(ram_budget_bytes: usize) -> (Option<ImmutableRangeCache>, bool) {
    if ram_budget_bytes == 0 {
        return (None, true);
    }
    let mut fallback = RangeCacheConfig::memory_only(ram_budget_bytes);
    fallback.key_namespace = "memory-only".into();
    match ImmutableRangeCache::open(fallback).await {
        Ok(cache) => (Some(cache), true),
        Err(error) => {
            tracing::error!(%error, ram_budget_bytes, "RAM-only range cache did not open either");
            (None, true)
        }
    }
}

/// Synchronous usage probe for the aggregate cache-budget reporter. It never
/// initializes the async range cache as a side effect.
pub fn shared_range_cache_usage_bytes() -> usize {
    SHARED_RANGE_CACHE
        .get()
        .and_then(Option::as_ref)
        .map_or(0, ImmutableRangeCache::memory_usage_bytes)
}

/// Snapshot an already-initialized shared cache without creating one.
///
/// `None` means either no range read has initialized the tier yet or the
/// sampled configuration disabled it. Both states deliberately render as
/// `enabled=0` at the server metrics layer.
pub fn shared_range_cache_snapshot() -> Option<SharedRangeCacheSnapshot> {
    SHARED_RANGE_CACHE
        .get()
        .and_then(Option::as_ref)
        .map(|cache| SharedRangeCacheSnapshot {
            ram_budget_bytes: cache.ram_budget_bytes(),
            memory_capacity_bytes: cache.memory_capacity_bytes(),
            memory_usage_bytes: cache.memory_usage_bytes(),
            write_buffer_reservation_bytes: cache.write_buffer_reservation_bytes(),
            disk_index_estimate_bytes: cache.disk_index_estimate_bytes(),
            disk_index_full_estimate_bytes: cache.disk_index_full_estimate_bytes(),
            disk_index_entries: cache.disk_index_usage().0,
            disk_capacity_bytes: cache.disk_capacity_bytes(),
            disk_read_bytes: cache.disk_read_bytes(),
            disk_write_bytes: cache.disk_write_bytes(),
            stats: cache.stats(),
            device: cache.device_stats(),
        })
}

/// Move the shared range cache's RAM budget (3.8, [`crate::cache_governor`]),
/// without initializing it. Returns whether the tier was resized.
pub(crate) fn set_shared_range_cache_ram_budget(bytes: usize) -> bool {
    SHARED_RANGE_CACHE
        .get()
        .and_then(Option::as_ref)
        .is_some_and(|cache| cache.set_ram_budget(bytes))
}

/// What the elastic cache budget (3.8) reads of the shared range cache, when
/// it is open and serving: `(RAM budget in effect, RAM tier capacity, RAM
/// tier usage, lookups the RAM tier did not answer, all lookups)`.
pub(crate) fn shared_range_cache_elastic_view() -> Option<(usize, usize, usize, u64, u64)> {
    let cache = SHARED_RANGE_CACHE.get().and_then(Option::as_ref)?;
    if !cache.is_ready() {
        return None;
    }
    let stats = cache.stats();
    let missed = stats.disk_hits.saturating_add(stats.misses);
    Some((
        cache.ram_budget_now_bytes(),
        cache.memory_capacity_bytes(),
        cache.memory_usage_bytes(),
        missed,
        missed.saturating_add(stats.memory_hits),
    ))
}

/// Shed about `bytes` from the shared range cache's RAM tier (3.8), without
/// initializing it. Returns the bytes released.
pub(crate) fn shed_shared_range_cache_memory(bytes: usize) -> usize {
    SHARED_RANGE_CACHE
        .get()
        .and_then(Option::as_ref)
        .map_or(0, |cache| cache.shed_memory(bytes))
}

/// Reclaim the shared range cache's RAM tier without initializing it and
/// without destroying its persistent NVMe contents.
pub(crate) fn clear_shared_range_cache_memory() {
    if let Some(cache) = SHARED_RANGE_CACHE.get().and_then(Option::as_ref) {
        cache.clear_memory();
    }
}

/// The process's soft open-file limit (`RLIMIT_NOFILE`); `None` when it is
/// unlimited or unknown.
fn open_file_limit() -> Option<usize> {
    #[cfg(unix)]
    {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: getrlimit only writes the struct passed.
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } == 0
            && limit.rlim_cur != libc::RLIM_INFINITY
        {
            return usize::try_from(limit.rlim_cur).ok();
        }
    }
    None
}

/// Foyer opens every block file at start and keeps it open. A device whose
/// block files would take more than half of the open-file `limit` is lowered
/// to the capacity that fits (logged), instead of failing to open with
/// `EMFILE` or leaving the engine too few descriptors for its connections,
/// spool files and object reads. A limit too small for eight blocks is an
/// open failure (the cache then runs from RAM only).
fn fit_block_files_to_fd_limit(
    config: &mut RangeCacheConfig,
    limit: Option<usize>,
) -> Result<(), RangeCacheError> {
    let Some(limit) = limit else {
        return Ok(());
    };
    let block = config.block_size_bytes.max(PAGE_BYTES);
    let allowed = limit / BLOCK_FILE_SHARE_OF_FD_LIMIT;
    let blocks = config.disk_capacity_bytes / block;
    if blocks <= allowed {
        return Ok(());
    }
    if allowed < 8 {
        return Err(RangeCacheError::Io(std::io::Error::other(format!(
            "the open-file limit {limit} leaves no room for the {blocks} block files of the \
             NVMe range cache; raise RLIMIT_NOFILE or NAMIDB_NVME_CACHE_BLOCK_BYTES"
        ))));
    }
    let capacity = allowed * block;
    tracing::warn!(
        requested_bytes = config.disk_capacity_bytes,
        effective_bytes = capacity,
        open_file_limit = limit,
        block_bytes = block,
        "NVMe range-cache capacity lowered to the block files the open-file limit allows"
    );
    config.disk_capacity_bytes = capacity;
    Ok(())
}

/// Lay out `dir` for a device of `capacity` bytes in `block`-byte files.
///
/// A directory recorded with another block size is emptied: its entries
/// would be looked for at the wrong offsets (Foyer's checksums reject them,
/// but every one would cost a device read and a refetch). Block files past
/// the device's last block, left by a larger capacity, are removed: Foyer
/// never opens them again, so they would hold their disk space forever. A
/// directory without a record (3.6.0) keeps its block files.
fn prepare_block_files(dir: &Path, block: usize, capacity: usize) -> Result<(), RangeCacheError> {
    let marker = dir.join(GEOMETRY_FILE);
    let wanted = format!("block_bytes={block}\n");
    let recorded = match std::fs::read_to_string(&marker) {
        Ok(recorded) => Some(recorded),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    let reset = recorded
        .as_deref()
        .is_some_and(|recorded| recorded != wanted);
    let blocks = capacity / block.max(PAGE_BYTES);
    let (mut removed, mut removed_bytes) = (0usize, 0u64);
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let Some(index) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.strip_prefix(FOYER_BLOCK_FILE_PREFIX))
            .and_then(|index| index.parse::<usize>().ok())
        else {
            continue;
        };
        if reset || index >= blocks {
            removed_bytes += entry.metadata().map_or(0, |meta| meta.len());
            std::fs::remove_file(entry.path())?;
            removed += 1;
        }
    }
    if removed > 0 {
        tracing::warn!(
            path = %dir.display(),
            removed,
            removed_bytes,
            block_bytes = block,
            capacity_bytes = capacity,
            geometry_changed = reset,
            "range cache: removed block files the device no longer uses"
        );
    }
    if recorded.as_deref() != Some(wanted.as_str()) {
        let staging = dir.join(format!("{GEOMETRY_FILE}.tmp"));
        std::fs::write(&staging, &wanted)?;
        std::fs::rename(&staging, &marker)?;
    }
    Ok(())
}

/// Fewest block files a device is opened with; less is served from RAM.
const MIN_DEVICE_BLOCK_FILES: usize = 8;

/// Outcome of reserving one block file's space.
#[derive(Debug, PartialEq, Eq)]
enum Reservation {
    Reserved,
    /// The filesystem has no room (or the quota is used up).
    NoSpace,
    /// The filesystem cannot reserve space; the device keeps sparse files.
    Unsupported,
}

/// Reserve `len` bytes of disk space for `file` without writing it.
fn reserve_file_space(file: &File, len: u64) -> std::io::Result<Reservation> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let len = libc::off_t::try_from(len).map_err(std::io::Error::other)?;
        loop {
            // SAFETY: a valid open descriptor and no buffers.
            let rc = unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, len) };
            if rc == 0 {
                return Ok(Reservation::Reserved);
            }
            let error = std::io::Error::last_os_error();
            return match error.raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(libc::ENOSPC) | Some(libc::EDQUOT) => Ok(Reservation::NoSpace),
                Some(libc::EOPNOTSUPP) | Some(libc::ENOSYS) => Ok(Reservation::Unsupported),
                _ => Err(error),
            };
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, len);
        Ok(Reservation::Unsupported)
    }
}

/// Reserve the disk space of every block file of a `capacity`-byte device
/// of `block`-byte files in `dir`, returning the capacity that fits.
///
/// Existing block files keep their contents (only their holes are
/// allocated). When the filesystem runs out of room, the block file that did
/// not fit and every later one are removed and the device is lowered to the
/// blocks that were reserved; fewer than [`MIN_DEVICE_BLOCK_FILES`] is an
/// error, which serves the cache from RAM.
fn reserve_block_files(
    dir: &Path,
    block: usize,
    capacity: usize,
    reserve: fn(&File, u64) -> std::io::Result<Reservation>,
) -> Result<usize, RangeCacheError> {
    let block = block.max(PAGE_BYTES);
    let blocks = capacity / block;
    let path_of = |index: usize| dir.join(format!("{FOYER_BLOCK_FILE_PREFIX}{index:08}"));
    let started = std::time::Instant::now();
    for index in 0..blocks {
        let path = path_of(index);
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)?;
        match reserve(&file, block as u64)? {
            Reservation::Reserved => {}
            Reservation::Unsupported => {
                tracing::warn!(
                    path = %dir.display(),
                    "range cache: the filesystem cannot reserve the device's space; \
                     a full filesystem will fail device writes"
                );
                return Ok(capacity);
            }
            Reservation::NoSpace => {
                drop(file);
                for later in index..blocks {
                    match std::fs::remove_file(path_of(later)) {
                        Ok(()) => {}
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(error) => return Err(error.into()),
                    }
                }
                if index < MIN_DEVICE_BLOCK_FILES {
                    return Err(RangeCacheError::Io(std::io::Error::new(
                        std::io::ErrorKind::StorageFull,
                        format!(
                            "no room for the NVMe range cache in {}: {index} of {blocks} \
                             block files of {block} bytes fit",
                            dir.display()
                        ),
                    )));
                }
                tracing::warn!(
                    path = %dir.display(),
                    requested_bytes = capacity,
                    effective_bytes = index * block,
                    block_bytes = block,
                    "NVMe range-cache capacity lowered to the disk space there is"
                );
                return Ok(index * block);
            }
        }
    }
    tracing::debug!(
        path = %dir.display(),
        blocks,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "range cache: device space reserved"
    );
    Ok(capacity)
}

fn lock_cache_directory(path: &Path) -> Result<File, RangeCacheError> {
    let lock_path = path.join(".namidb-range-cache.lock");
    // The lock file's contents are irrelevant, but it must never be truncated:
    // a concurrent holder may already be blocked on it.
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)?;
    file.try_lock_exclusive()
        .map_err(|source| RangeCacheError::DirectoryBusy {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(file)
}

/// Probe file [`probe_direct_io`] writes and removes in a cache directory.
const DIRECT_IO_PROBE_FILE: &str = ".namidb-direct-io-probe";
/// Name prefix of Foyer's block files (foyer-storage `FsDevice`).
const FOYER_BLOCK_FILE_PREFIX: &str = "foyer-storage-direct-fs-";

/// Decide whether a cache directory's device uses direct I/O.
///
/// `open_direct` opens an existing block file the way Foyer does in direct
/// mode. A block file it cannot open for lack of permission (typically
/// `O_NOATIME` on a file owned by another uid, after the directory was laid
/// out by another user) would fail the whole device open, so it is deleted
/// first: the cache is reconstructible and the directory lock is held. If
/// one cannot be deleted, `Auto` keeps the page cache and `On` fails.
fn resolve_direct_io(
    dir: &Path,
    mode: DirectIoMode,
    open_direct: impl Fn(&Path) -> std::io::Result<()>,
) -> Result<bool, RangeCacheError> {
    if mode == DirectIoMode::Off {
        return Ok(false);
    }
    let refuse = |error: std::io::Error| -> Result<bool, RangeCacheError> {
        match mode {
            DirectIoMode::On => Err(RangeCacheError::Io(std::io::Error::new(
                error.kind(),
                format!(
                    "{NVME_CACHE_DIRECT_IO_ENV}=on but {} refuses direct I/O: {error}",
                    dir.display()
                ),
            ))),
            _ => {
                tracing::warn!(
                    path = %dir.display(),
                    %error,
                    "direct I/O unavailable for the NVMe range cache; device I/O uses the page cache"
                );
                Ok(false)
            }
        }
    };
    let mut discarded = 0usize;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if !entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(FOYER_BLOCK_FILE_PREFIX))
        {
            continue;
        }
        let path = entry.path();
        match open_direct(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => {
                if let Err(error) = std::fs::remove_file(&path) {
                    return refuse(error);
                }
                discarded += 1;
            }
            Err(error) => return refuse(error),
        }
    }
    if discarded > 0 {
        tracing::warn!(
            path = %dir.display(),
            discarded,
            "range cache: discarded block files this process cannot open for direct I/O"
        );
    }
    match probe_direct_io(dir) {
        Ok(()) => Ok(true),
        Err(error) => refuse(error),
    }
}

/// Open `path` read-write with `O_DIRECT | O_NOATIME`, as Foyer's direct
/// device does.
#[cfg(target_os = "linux")]
fn open_block_file_direct(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt as _;
    OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_DIRECT | libc::O_NOATIME)
        .open(path)
        .map(drop)
}

#[cfg(not(target_os = "linux"))]
fn open_block_file_direct(_path: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "direct I/O for the range cache is Linux-only",
    ))
}

/// A page-aligned window of `buffer`.
#[cfg(target_os = "linux")]
fn aligned_page(buffer: &mut [u8]) -> &mut [u8] {
    let offset = (PAGE_BYTES - (buffer.as_ptr() as usize) % PAGE_BYTES) % PAGE_BYTES;
    &mut buffer[offset..offset + PAGE_BYTES]
}

/// Write and read back one aligned page with `O_DIRECT | O_NOATIME` in
/// `dir`: what Foyer's direct device needs from the filesystem (some FUSE,
/// network and older tmpfs mounts refuse `O_DIRECT`).
#[cfg(target_os = "linux")]
fn probe_direct_io(dir: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::{FileExt as _, OpenOptionsExt as _};
    let path = dir.join(DIRECT_IO_PROBE_FILE);
    let _ = std::fs::remove_file(&path);
    let probe = || -> std::io::Result<()> {
        let file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .custom_flags(libc::O_DIRECT | libc::O_NOATIME)
            .open(&path)?;
        let mut written = vec![0u8; 2 * PAGE_BYTES];
        let written = aligned_page(&mut written);
        for (index, byte) in written.iter_mut().enumerate() {
            *byte = (index % 251) as u8 ^ 0x5a;
        }
        file.write_all_at(written, 0)?;
        let mut read = vec![0u8; 2 * PAGE_BYTES];
        let read = aligned_page(&mut read);
        file.read_exact_at(read, 0)?;
        if read != written {
            return Err(std::io::Error::other(
                "direct I/O probe read back different bytes",
            ));
        }
        Ok(())
    };
    let result = probe();
    let _ = std::fs::remove_file(&path);
    result
}

#[cfg(not(target_os = "linux"))]
fn probe_direct_io(_dir: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "direct I/O for the range cache is Linux-only",
    ))
}

fn hash_part(hasher: &mut blake3::Hasher, part: &[u8]) {
    hasher.update(&(part.len() as u64).to_le_bytes());
    hasher.update(part);
}

/// Default size of each write buffer. 3.5.4 carved a quarter of the RAM
/// share per buffer (half of it for both), which more than halved the RAM
/// tier of small plans; a sixteenth (2-16 MiB, at most a quarter) keeps the
/// device fed with far less. `sized` false is the 3.5.4 formula.
fn default_write_buffer_bytes(ram_budget_bytes: usize, sized: bool) -> usize {
    if ram_budget_bytes == 0 {
        return 0;
    }
    if !sized {
        // 3.5.4's formula, aligned: an unaligned quarter (any budget under
        // 64 MiB that is not a multiple of 16 KiB, as the proportional cache
        // plan produces) used to fail the configuration.
        let buffer = (ram_budget_bytes / 4)
            .clamp(PAGE_BYTES, DEFAULT_NVME_CACHE_WRITE_BUFFER_BYTES)
            .min(ram_budget_bytes);
        return align_down(buffer, PAGE_BYTES).max(PAGE_BYTES.min(ram_budget_bytes));
    }
    let buffer = (ram_budget_bytes / 16)
        .clamp(
            MIN_SIZED_WRITE_BUFFER_BYTES,
            DEFAULT_NVME_CACHE_WRITE_BUFFER_BYTES,
        )
        .min(ram_budget_bytes / 4);
    align_down(buffer, PAGE_BYTES).max(PAGE_BYTES)
}

fn align_up(value: usize, alignment: usize) -> Result<usize, RangeCacheError> {
    let remainder = value % alignment;
    if remainder == 0 {
        return Ok(value);
    }
    value
        .checked_add(alignment - remainder)
        .ok_or_else(|| RangeCacheError::Configuration("alignment calculation overflow".into()))
}

fn align_down(value: usize, alignment: usize) -> usize {
    value - value % alignment
}

fn optional_nonempty_env(name: &str) -> Result<Option<String>, RangeCacheError> {
    match std::env::var(name) {
        Ok(value) => {
            let value = value.trim();
            Ok((!value.is_empty()).then(|| value.to_owned()))
        }
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(RangeCacheError::Configuration(format!(
            "{name} is not valid UTF-8"
        ))),
    }
}

/// `1`/`true`/`on` or `0`/`false`/`off` (any case); unset or empty is `None`.
fn optional_switch_env(name: &str) -> Result<Option<bool>, RangeCacheError> {
    let Some(raw) = optional_nonempty_env(name)? else {
        return Ok(None);
    };
    if ["1", "true", "on"]
        .iter()
        .any(|value| raw.eq_ignore_ascii_case(value))
    {
        Ok(Some(true))
    } else if ["0", "false", "off"]
        .iter()
        .any(|value| raw.eq_ignore_ascii_case(value))
    {
        Ok(Some(false))
    } else {
        Err(RangeCacheError::Configuration(format!(
            "{name} must be 1 or 0, got {raw:?}"
        )))
    }
}

fn optional_usize_env(name: &str) -> Result<Option<usize>, RangeCacheError> {
    match std::env::var(name) {
        Ok(value) if value.trim().is_empty() => Ok(None),
        Ok(value) => value.trim().parse::<usize>().map(Some).map_err(|error| {
            RangeCacheError::Configuration(format!("{name} must be an exact byte count: {error}"))
        }),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(RangeCacheError::Configuration(format!(
            "{name} is not valid UTF-8"
        ))),
    }
}

#[cfg(test)]
#[path = "range_cache_fault_tests.rs"]
mod fault_tests;

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::time::Duration;

    use object_store::memory::InMemory;
    use object_store::{ObjectStoreExt, PutPayload};

    use super::*;

    /// rW12-4: the per-object cap settings read 1-1024, keep the default
    /// when unset or malformed (a test-only variable name: the real ones are
    /// read once per process).
    #[test]
    fn object_read_caps_parse_their_setting() {
        const NAME: &str = "NAMIDB_TEST_RW12_OBJECT_READS";
        std::env::remove_var(NAME);
        assert_eq!(object_reads_from_env(NAME, 128), 128);
        for (raw, want) in [
            ("64", 64),
            (" 512 ", 512),
            ("0", 1),
            ("5000", 1024),
            ("x", 128),
            ("", 128),
        ] {
            std::env::set_var(NAME, raw);
            assert_eq!(object_reads_from_env(NAME, 128), want, "{raw:?}");
        }
        std::env::remove_var(NAME);
        assert_eq!(MAX_PINNED_OBJECT_SMALL_READS, 128);
        assert_eq!(MAX_PINNED_OBJECT_RANGE_READS, 16);
    }

    fn memory_config(bytes: usize) -> RangeCacheConfig {
        let mut config = RangeCacheConfig::memory_only(bytes);
        config.max_entry_bytes = bytes / 2;
        config.page_size_bytes = config.max_entry_bytes.min(4096);
        config.key_namespace = "test-memory".into();
        config
    }

    fn hybrid_config(path: &Path) -> RangeCacheConfig {
        let mut config = RangeCacheConfig::hybrid(2 * 1024 * 1024, path, 32 * 1024 * 1024);
        config.max_entry_bytes = 64 * 1024;
        config.page_size_bytes = 16 * 1024;
        config.block_size_bytes = 1024 * 1024;
        config.write_buffer_bytes = 256 * 1024;
        config.key_namespace = "test-hybrid".into();
        config
    }

    #[test]
    fn generation_and_range_are_part_of_the_stable_key() {
        let config = memory_config(1024 * 1024);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let cache = runtime.block_on(ImmutableRangeCache::open(config)).unwrap();
        let a = ImmutableRangeKey::new("bucket/a", "etag-1", 0..4096).unwrap();
        let b = ImmutableRangeKey::new("bucket/a", "etag-2", 0..4096).unwrap();
        let c = ImmutableRangeKey::new("bucket/a", "etag-1", 4096..8192).unwrap();
        assert_ne!(cache.storage_key(&a), cache.storage_key(&b));
        assert_ne!(cache.storage_key(&a), cache.storage_key(&c));
        assert_eq!(cache.storage_key(&a), cache.storage_key(&a));

        let mut other_config = memory_config(1024 * 1024);
        other_config.key_namespace = "another-store".into();
        let other = runtime
            .block_on(ImmutableRangeCache::open(other_config))
            .unwrap();
        assert_ne!(
            cache.storage_key(&a),
            other.storage_key(&a),
            "store namespace must isolate identical paths and generations"
        );
    }

    #[tokio::test]
    async fn memory_only_cache_is_bounded_and_rejects_oversized_ranges() {
        let cache = ImmutableRangeCache::open(memory_config(16 * 1024))
            .await
            .unwrap();
        assert!(!cache.is_hybrid());
        let first = Bytes::from(vec![1; 4096]);
        assert!(cache
            .insert("objects/a", "v1", 0..4096, first.clone())
            .unwrap());
        assert_eq!(
            cache.get("objects/a", "v1", 0..4096).await.unwrap(),
            Some(first)
        );

        let too_large = Bytes::from(vec![2; 8193]);
        assert!(!cache.insert("objects/b", "v1", 0..8193, too_large).unwrap());
        assert!(cache.memory_usage_bytes() <= cache.memory_capacity_bytes());
        assert_eq!(cache.stats().admission_rejections, 1);

        cache.clear_memory();
        assert_eq!(cache.memory_usage_bytes(), 0);
        assert!(cache
            .get("objects/a", "v1", 0..4096)
            .await
            .unwrap()
            .is_none());
    }

    /// 3.8 (elastic cache budget): moving the RAM budget resizes the RAM
    /// tier at once (evicting down when it shrinks), a shed releases bytes
    /// and keeps the capacity, and the configured budget comes back.
    #[tokio::test]
    async fn the_ram_budget_moves_and_sheds_without_changing_the_configuration() {
        let cache = ImmutableRangeCache::open(memory_config(256 * 1024))
            .await
            .unwrap();
        let configured = cache.memory_capacity_bytes();
        assert_eq!(cache.ram_budget_now_bytes(), 256 * 1024);
        for i in 0..48u64 {
            let value = Bytes::from(vec![i as u8; 4096]);
            assert!(cache
                .insert(&format!("objects/{i}"), "v1", 0..4096, value)
                .unwrap());
        }
        let full = cache.memory_usage_bytes();
        assert!(full > 128 * 1024, "{full}");

        assert!(cache.set_ram_budget(64 * 1024));
        assert_eq!(cache.ram_budget_now_bytes(), 64 * 1024);
        assert_eq!(cache.memory_capacity_bytes(), 64 * 1024);
        assert!(cache.memory_usage_bytes() <= 64 * 1024);
        assert!(!cache.set_ram_budget(64 * 1024), "already in effect");

        assert!(cache.set_ram_budget(512 * 1024));
        assert_eq!(cache.memory_capacity_bytes(), 512 * 1024);
        for i in 0..96u64 {
            let value = Bytes::from(vec![i as u8; 4096]);
            cache
                .insert(&format!("objects/{i}"), "v1", 0..4096, value)
                .unwrap();
        }
        let grown = cache.memory_usage_bytes();
        assert!(grown > 256 * 1024, "the borrowed room is used: {grown}");

        let released = cache.shed_memory(128 * 1024);
        assert!(released >= 64 * 1024, "{released}");
        assert_eq!(cache.memory_capacity_bytes(), 512 * 1024);
        assert!(cache.memory_usage_bytes() <= grown - released + 4096 + 64);

        assert!(cache.set_ram_budget(256 * 1024));
        assert_eq!(cache.memory_capacity_bytes(), configured);
        assert_eq!(cache.config().ram_budget_bytes, 256 * 1024);
    }

    #[tokio::test]
    async fn mismatched_range_payload_is_never_admitted() {
        let cache = ImmutableRangeCache::open(memory_config(64 * 1024))
            .await
            .unwrap();
        let error = cache
            .insert("objects/a", "v1", 10..20, Bytes::from_static(b"short"))
            .unwrap_err();
        assert!(matches!(
            error,
            RangeCacheError::ValueLengthMismatch {
                expected: 10,
                actual: 5,
                ..
            }
        ));
        assert!(cache
            .get("objects/a", "v1", 10..20)
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_read_through_miss_is_single_flight() {
        let cache = ImmutableRangeCache::open(memory_config(1024 * 1024))
            .await
            .unwrap();
        let fetches = Arc::new(AtomicUsize::new(0));
        let mut tasks = Vec::new();
        for _ in 0..16 {
            let cache = cache.clone();
            let fetches = fetches.clone();
            tasks.push(tokio::spawn(async move {
                cache
                    .get_or_fetch("objects/a", "v1", 0..4096, move || async move {
                        fetches.fetch_add(1, AtomicOrdering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        Ok::<_, anyhow::Error>(Bytes::from(vec![7; 4096]))
                    })
                    .await
                    .unwrap()
            }));
        }
        for task in tasks {
            assert_eq!(task.await.unwrap().len(), 4096);
        }
        assert_eq!(fetches.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(cache.stats().outer_fetches, 1);
        assert!(cache.memory_usage_bytes() <= cache.memory_capacity_bytes());
    }

    #[tokio::test]
    async fn object_reader_pins_generation_and_coalesces_overlapping_ranges() {
        let mut config = memory_config(1024 * 1024);
        config.page_size_bytes = 4096;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = ObjectPath::from("objects/paged");
        let body = Bytes::from((0..16 * 1024).map(|value| value as u8).collect::<Vec<_>>());
        store
            .put(&location, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();

        let first = cache
            .read_meta_range(store.clone(), &meta, 100..300)
            .await
            .unwrap();
        assert_eq!(first, body.slice(100..300));
        let second = cache
            .read_meta_range(store.clone(), &meta, 250..500)
            .await
            .unwrap();
        assert_eq!(second, body.slice(250..500));
        assert_eq!(
            cache.stats().outer_fetches,
            1,
            "both subranges normalize to the same 4 KiB page"
        );
        assert_eq!(cache.stats().memory_hits, 1);

        let crossing = cache
            .read_meta_range(store.clone(), &meta, 4000..5000)
            .await
            .unwrap();
        assert_eq!(crossing, body.slice(4000..5000));
        assert_eq!(
            cache.stats().outer_fetches,
            2,
            "the already-hot first page is reused and only the next page is fetched"
        );

        let wrong = PinnedObjectGeneration::ETag("\"not-the-object-etag\"".into());
        let error = cache
            .read_object_range(store, &location, &wrong, meta.size, 8192..8200)
            .await
            .unwrap_err();
        assert!(
            matches!(error, RangeCacheError::Foyer(_)),
            "object-store precondition failure is surfaced, got {error:?}"
        );
    }

    #[test]
    fn cache_keys_survive_a_restart_but_not_a_different_store() {
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let open = |path: &std::path::Path| -> Arc<dyn ObjectStore> {
            Arc::new(object_store::local::LocalFileSystem::new_with_prefix(path).unwrap())
        };
        // A new process opens a new store instance over the same data.
        assert_eq!(
            cache_store_token(&open(dir.path())),
            cache_store_token(&open(dir.path()))
        );
        assert_ne!(
            cache_store_token(&open(dir.path())),
            cache_store_token(&open(other.path()))
        );
        // In-memory stores number their e_tags per instance.
        let a: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let b: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        assert_ne!(cache_store_token(&a), cache_store_token(&b));
    }

    #[tokio::test]
    async fn block_and_fine_reads_fetch_only_what_they_need() {
        let mut config = memory_config(8 * 1024 * 1024);
        config.page_size_bytes = DEFAULT_RANGE_CACHE_PAGE_BYTES;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = ObjectPath::from("objects/granularity");
        let body = Bytes::from(
            (0..1024 * 1024u32)
                .map(|value| (value % 251) as u8)
                .collect::<Vec<_>>(),
        );
        store
            .put(&location, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();
        let generation = PinnedObjectGeneration::from_meta(&meta).unwrap();
        let counters = Arc::new(PinnedObjectRangeCounters::default());
        let read = |range: Range<u64>, granularity| {
            let cache = cache.clone();
            let store = store.clone();
            let location = location.clone();
            let generation = generation.clone();
            let counters = counters.clone();
            async move {
                cache
                    .read_object_range_limited(
                        store,
                        &location,
                        &generation,
                        meta.size,
                        range,
                        None,
                        Some(counters),
                        granularity,
                    )
                    .await
                    .unwrap()
            }
        };
        let remote = || {
            (
                counters.remote_requests.load(Ordering::Relaxed),
                counters.remote_bytes.load(Ordering::Relaxed),
            )
        };

        // An unaligned block is one GET of exactly its bytes, then a hit.
        let block = 300_001..380_017;
        assert_eq!(
            read(block.clone(), ReadGranularity::Block).await,
            body.slice(300_001..380_017)
        );
        assert_eq!(remote(), (1, 80_016));
        read(block, ReadGranularity::Block).await;
        assert_eq!(remote(), (1, 80_016));

        // A 4 KiB row costs one fine page, not a configured page.
        let row = 600_000..604_096;
        assert_eq!(
            read(row.clone(), ReadGranularity::Fine).await,
            body.slice(600_000..604_096)
        );
        assert_eq!(remote(), (2, 80_016 + FINE_RANGE_PAGE_BYTES));
        // Another row in the same fine page is a hit.
        read(601_000..602_000, ReadGranularity::Fine).await;
        assert_eq!(remote().0, 2);

        // Pages keep the configured size.
        read(900_000..900_100, ReadGranularity::Pages).await;
        assert_eq!(
            remote(),
            (
                3,
                80_016 + FINE_RANGE_PAGE_BYTES + DEFAULT_RANGE_CACHE_PAGE_BYTES as u64
            )
        );
    }

    #[tokio::test]
    async fn primed_blocks_are_read_in_large_spans_and_then_hit_as_blocks() {
        let mut config = memory_config(8 * 1024 * 1024);
        config.page_size_bytes = DEFAULT_RANGE_CACHE_PAGE_BYTES;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = ObjectPath::from("objects/primed");
        let body = Bytes::from(
            (0..1024 * 1024u32)
                .map(|value| (value % 241) as u8)
                .collect::<Vec<_>>(),
        );
        store
            .put(&location, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();
        let source =
            PinnedObjectRangeSource::from_meta_with_cache(store, meta, Some(cache)).unwrap();
        // 64 contiguous 3 KiB blocks, a gap too large to read through, and
        // 16 more: three spans of at most 100 KiB.
        let mut blocks: Vec<Range<u64>> = (0..64u64)
            .map(|i| 10_000 + i * 3_072..10_000 + (i + 1) * 3_072)
            .collect();
        blocks.extend((0..16u64).map(|i| 700_000 + i * 3_072..700_000 + (i + 1) * 3_072));
        let primed = source.prime_blocks(&blocks, 100 * 1024, 2).await.unwrap();
        assert_eq!(primed.len(), blocks.len());
        for (range, bytes) in blocks.iter().zip(&primed) {
            assert_eq!(bytes, &body.slice(range.start as usize..range.end as usize));
        }
        let after_prime = source.stats();
        assert_eq!(after_prime.remote_requests, 3);
        // Every block is now an exact Block entry: no further remote reads.
        let again = source
            .read_ranges_as(&blocks, ReadGranularity::Block)
            .await
            .unwrap();
        assert_eq!(again, primed);
        assert_eq!(source.stats().remote_requests, after_prime.remote_requests);
        // Unsorted or overlapping input is refused.
        assert!(source
            .prime_blocks(&[20..30, 10..25], 1024, 1)
            .await
            .is_err());
    }

    #[tokio::test]
    async fn coalesced_block_reads_hit_cached_blocks_and_fetch_only_misses() {
        let mut config = memory_config(8 * 1024 * 1024);
        config.page_size_bytes = DEFAULT_RANGE_CACHE_PAGE_BYTES;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = ObjectPath::from("objects/coalesced");
        let body = Bytes::from(
            (0..1024 * 1024u32)
                .map(|value| (value % 239) as u8)
                .collect::<Vec<_>>(),
        );
        store
            .put(&location, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();
        let source =
            PinnedObjectRangeSource::from_meta_with_cache(store, meta, Some(cache)).unwrap();
        let blocks: Vec<Range<u64>> = (0..32u64)
            .map(|i| 50_000 + i * 2_000..50_000 + (i + 1) * 2_000)
            .collect();
        // Unordered, with a repeat: results follow the input order.
        let request = vec![
            blocks[7].clone(),
            blocks[0].clone(),
            blocks[7].clone(),
            blocks[3].clone(),
        ];
        let first = source.read_blocks_coalesced(&request).await.unwrap();
        for (range, bytes) in request.iter().zip(&first) {
            assert_eq!(bytes, &body.slice(range.start as usize..range.end as usize));
        }
        assert_eq!(
            source.stats().remote_requests,
            1,
            "one span for nearby blocks"
        );
        // Cached blocks are not fetched again; only the new ones are.
        let all = source.read_blocks_coalesced(&blocks).await.unwrap();
        for (range, bytes) in blocks.iter().zip(&all) {
            assert_eq!(bytes, &body.slice(range.start as usize..range.end as usize));
        }
        let after = source.stats().remote_requests;
        assert!(after <= 3, "misses go out as spans: {after}");
        source.read_blocks_coalesced(&blocks).await.unwrap();
        assert_eq!(source.stats().remote_requests, after, "all blocks now hit");
    }

    /// A store that counts data GETs and holds each one for `delay`, so
    /// concurrent readers of the same cold range overlap in flight.
    #[derive(Debug)]
    struct SlowCountingStore {
        inner: Arc<dyn ObjectStore>,
        delay: Duration,
        gets: AtomicUsize,
    }

    impl fmt::Display for SlowCountingStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "SlowCountingStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for SlowCountingStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if !options.head {
                self.gets.fetch_add(1, AtomicOrdering::Relaxed);
                tokio::time::sleep(self.delay).await;
            }
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectPath>> {
            self.inner.delete_stream(locations)
        }
    }

    /// One object, a shared cache, and a slow counting store in front.
    async fn slow_source_fixture(
        delay: Duration,
    ) -> (
        Arc<SlowCountingStore>,
        ImmutableRangeCache,
        ObjectMeta,
        Bytes,
    ) {
        let mut config = memory_config(32 * 1024 * 1024);
        config.page_size_bytes = 64 * 1024;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        let store = Arc::new(SlowCountingStore {
            inner: Arc::new(InMemory::new()),
            delay,
            gets: AtomicUsize::new(0),
        });
        let location = ObjectPath::from("objects/shared-cold");
        let body = Bytes::from(
            (0..4 * 1024 * 1024u32)
                .map(|value| (value % 251) as u8)
                .collect::<Vec<_>>(),
        );
        store
            .put(&location, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();
        (store, cache, meta, body)
    }

    /// Neighbouring missing fine pages are one GET; a cached page splits a
    /// run only when the gap exceeds the limit; the bytes equal the
    /// page-by-page read and every page fetched is admitted as the Fine
    /// entry a later read hits.
    #[tokio::test]
    #[allow(clippy::single_range_in_vec_init)] // one-range slices are the case under test
    async fn coalesced_fine_reads_fetch_runs_and_admit_pages() {
        const P: u64 = FINE_RANGE_PAGE_BYTES;
        let (store, cache, meta, body) = slow_source_fixture(Duration::ZERO).await;
        let source = PinnedObjectRangeSource::from_meta_with_cache(
            store.clone() as Arc<dyn ObjectStore>,
            meta.clone(),
            Some(cache.clone()),
        )
        .unwrap();
        let gets = || store.gets.load(AtomicOrdering::Relaxed);
        let slice = |range: &Range<u64>| body.slice(range.start as usize..range.end as usize);

        // Three rows in three adjacent pages: one GET.
        let rows = vec![
            10 * P + 100..10 * P + 4196,
            11 * P..11 * P + 4096,
            12 * P + 5..13 * P,
        ];
        let read = source.read_fine_coalesced(&rows).await.unwrap();
        assert_eq!(gets(), 1);
        for (range, bytes) in rows.iter().zip(&read) {
            assert_eq!(bytes, &slice(range));
        }
        // 3.8 accounting: three missing pages are three misses (not a probe
        // miss and a read-through miss each) and one store fetch, the run's
        // GET (not one per page).
        let stats = cache.stats();
        assert_eq!(
            (stats.misses, stats.outer_fetches, stats.memory_hits),
            (3, 1, 0)
        );
        // Admitted as Fine pages: the per-page path now hits.
        source
            .read_ranges_as(&rows, ReadGranularity::Fine)
            .await
            .unwrap();
        assert_eq!(gets(), 1);
        let stats = cache.stats();
        assert_eq!(
            (stats.misses, stats.outer_fetches, stats.memory_hits),
            (3, 1, 3)
        );

        // Pages 20 and 23 around a cached page 22: a gap of two pages (one
        // unneeded, one cached) reads through, so 20..24 is one run.
        source
            .read_ranges_as(&[22 * P..22 * P + 10], ReadGranularity::Fine)
            .await
            .unwrap();
        let before = gets();
        let around = vec![
            20 * P..20 * P + 10,
            22 * P + 1..22 * P + 9,
            23 * P + 3..23 * P + 9,
        ];
        let read = source.read_fine_coalesced(&around).await.unwrap();
        assert_eq!(gets() - before, 1, "a gap of two pages reads through");
        for (range, bytes) in around.iter().zip(&read) {
            assert_eq!(bytes, &slice(range));
        }
        // Pages 30 and 34: a three-page gap splits the run.
        let before = gets();
        let apart = vec![30 * P..30 * P + 10, 34 * P..34 * P + 10];
        source.read_fine_coalesced(&apart).await.unwrap();
        assert_eq!(gets() - before, 2, "a gap above the limit splits");
        // A range spanning pages assembles across them; a run never
        // exceeds its span limit.
        let before = gets();
        let long = vec![40 * P + 7..47 * P + 3];
        let read = source
            .read_fine_coalesced_with(&long, 4 * P, FINE_COALESCE_MAX_GAP_PAGES)
            .await
            .unwrap();
        assert_eq!(read[0], slice(&long[0]));
        assert_eq!(gets() - before, 2, "8 pages in runs of at most 4");
        // Everything cached: no request at all; empty ranges are empty.
        let before = gets();
        let mixed = vec![10 * P + 1..10 * P + 2, 0..0, 46 * P..46 * P + 1];
        let read = source.read_fine_coalesced(&mixed).await.unwrap();
        assert_eq!(gets(), before);
        assert!(read[1].is_empty());
        assert_eq!(read[2], slice(&mixed[2]));
        // The last, short page of the object.
        let tail = vec![meta.size - 3..meta.size];
        assert_eq!(
            source.read_fine_coalesced(&tail).await.unwrap()[0],
            slice(&tail[0])
        );
        // Out-of-range requests are rejected before any read.
        assert!(source
            .read_fine_coalesced(&[meta.size - 1..meta.size + 1])
            .await
            .is_err());
    }

    /// Concurrent coalesced readers of the same cold pages share the GETs.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_coalesced_fine_reads_share_fetches() {
        let (store, cache, meta, body) = slow_source_fixture(Duration::from_millis(30)).await;
        let rows: Vec<Range<u64>> = (0..64u64)
            .map(|i| 200_000 + i * 9_000..200_000 + i * 9_000 + 4_096)
            .collect();
        let readers: Vec<_> = (0..8)
            .map(|_| {
                let source = PinnedObjectRangeSource::from_meta_with_cache(
                    store.clone() as Arc<dyn ObjectStore>,
                    meta.clone(),
                    Some(cache.clone()),
                )
                .unwrap();
                let rows = rows.clone();
                tokio::spawn(async move { source.read_fine_coalesced(&rows).await.unwrap() })
            })
            .collect();
        for reader in readers {
            for (range, bytes) in rows.iter().zip(reader.await.unwrap()) {
                assert_eq!(bytes, body.slice(range.start as usize..range.end as usize));
            }
        }
        // 64 rows 9 KB apart fill ~36 adjacent fine pages: a handful of
        // 1 MiB runs at most, shared by the eight readers (a reader that
        // looked up before the others admitted may start its own run).
        let gets = store.gets.load(AtomicOrdering::Relaxed);
        assert!(gets <= 8, "{gets} GETs");
    }

    /// A query past its deadline (or cancelled) starts no range read: every
    /// granularity answers with the query's interrupt and no GET leaves.
    #[tokio::test]
    async fn interrupted_queries_start_no_reads() {
        let (store, cache, meta, body) = slow_source_fixture(Duration::ZERO).await;
        let source = PinnedObjectRangeSource::from_meta_with_cache(
            store.clone() as Arc<dyn ObjectStore>,
            meta,
            Some(cache),
        )
        .unwrap();
        let ranges = vec![0..100, 70_000..90_000, 1_000_000..1_000_016];
        for granularity in [
            ReadGranularity::Pages,
            ReadGranularity::Block,
            ReadGranularity::Fine,
        ] {
            let expired = crate::cancel::with_deadline(
                Some(std::time::Instant::now()),
                source.read_ranges_as(&ranges, granularity),
            )
            .await;
            assert!(
                matches!(expired, Err(crate::error::Error::Timeout)),
                "{granularity:?}: {expired:?}"
            );
            let flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
            let cancelled =
                crate::cancel::with_cancel_flag(flag, source.read_range_as(0..10, granularity))
                    .await;
            assert!(matches!(cancelled, Err(crate::error::Error::Cancelled)));
        }
        assert_eq!(store.gets.load(AtomicOrdering::Relaxed), 0);
        // Unguarded, the same reads go out.
        let read = source
            .read_ranges_as(&ranges, ReadGranularity::Fine)
            .await
            .unwrap();
        assert_eq!(read[1], body.slice(70_000..90_000));
        assert!(store.gets.load(AtomicOrdering::Relaxed) > 0);
    }

    /// Concurrent queries that miss the same cold blocks, pages or fine rows
    /// (each through its own pinned source, as separate statements do) pay
    /// one GET per distinct cache entry, not one per caller.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_cold_reads_pay_one_get_per_entry() {
        const CALLERS: usize = 16;
        let blocks: Vec<Range<u64>> = (0..32u64)
            .map(|i| 100_000 + i * 20_000..100_000 + i * 20_000 + 12_345)
            .collect();
        for (granularity, expected) in [
            (ReadGranularity::Block, blocks.len()),
            // 100_000..732_345 spans 64 KiB pages 1..=11.
            (ReadGranularity::Pages, 11),
            // Each 12 KiB block touches one or two 16 KiB fine pages.
            (ReadGranularity::Fine, {
                let mut pages: Vec<u64> = blocks
                    .iter()
                    .flat_map(|b| {
                        (b.start / FINE_RANGE_PAGE_BYTES)..=((b.end - 1) / FINE_RANGE_PAGE_BYTES)
                    })
                    .collect();
                pages.dedup();
                pages.len()
            }),
        ] {
            let (store, cache, meta, body) = slow_source_fixture(Duration::from_millis(30)).await;
            let readers: Vec<_> = (0..CALLERS)
                .map(|_| {
                    let source = PinnedObjectRangeSource::from_meta_with_cache(
                        store.clone() as Arc<dyn ObjectStore>,
                        meta.clone(),
                        Some(cache.clone()),
                    )
                    .unwrap();
                    let blocks = blocks.clone();
                    tokio::spawn(async move {
                        source.read_ranges_as(&blocks, granularity).await.unwrap()
                    })
                })
                .collect();
            for reader in readers {
                let read = reader.await.unwrap();
                for (range, bytes) in blocks.iter().zip(&read) {
                    assert_eq!(bytes, &body.slice(range.start as usize..range.end as usize));
                }
            }
            assert_eq!(
                store.gets.load(AtomicOrdering::Relaxed),
                expected,
                "{granularity:?}: {CALLERS} concurrent callers"
            );
        }
    }

    /// The warm-up's span reads skip blocks the cache already holds, and
    /// concurrent warm-ups (or a warm-up racing a query) share the fetch of
    /// each block instead of each issuing its own span GET.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn primed_blocks_share_in_flight_fetches_and_skip_cached_blocks() {
        const CALLERS: usize = 8;
        let blocks: Vec<Range<u64>> = (0..64u64)
            .map(|i| 200_000 + i * 3_072..200_000 + (i + 1) * 3_072)
            .collect();
        let source_of =
            |store: &Arc<SlowCountingStore>, cache: &ImmutableRangeCache, meta: &ObjectMeta| {
                PinnedObjectRangeSource::from_meta_with_cache(
                    store.clone() as Arc<dyn ObjectStore>,
                    meta.clone(),
                    Some(cache.clone()),
                )
                .unwrap()
            };

        // Overlapping primes of the same cold blocks: the others start once
        // the first one's span GET is in flight. One span GET in all.
        let (store, cache, meta, body) = slow_source_fixture(Duration::from_millis(200)).await;
        let spawn_prime = || {
            let source = source_of(&store, &cache, &meta);
            let blocks = blocks.clone();
            tokio::spawn(async move { source.prime_blocks(&blocks, 1024 * 1024, 4).await })
        };
        let mut primes = vec![spawn_prime()];
        while store.gets.load(AtomicOrdering::Relaxed) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        // The GET can start (on another worker) before the first prime has
        // registered its last blocks; give it time to, well inside the GET.
        tokio::time::sleep(Duration::from_millis(20)).await;
        primes.extend((1..CALLERS).map(|_| spawn_prime()));
        for prime in primes {
            let primed = prime.await.unwrap().unwrap();
            for (range, bytes) in blocks.iter().zip(&primed) {
                assert_eq!(bytes, &body.slice(range.start as usize..range.end as usize));
            }
        }
        let concurrent_primes = store.gets.load(AtomicOrdering::Relaxed);

        // Priming blocks that are already cached reads nothing.
        source_of(&store, &cache, &meta)
            .prime_blocks(&blocks, 1024 * 1024, 4)
            .await
            .unwrap();
        let warm_prime = store.gets.load(AtomicOrdering::Relaxed) - concurrent_primes;

        // A query over the same cold blocks while the warm-up's GET is in
        // flight.
        let (store2, cache2, meta2, _) = slow_source_fixture(Duration::from_millis(200)).await;
        let prime = {
            let source = source_of(&store2, &cache2, &meta2);
            let blocks = blocks.clone();
            tokio::spawn(async move { source.prime_blocks(&blocks, 1024 * 1024, 4).await })
        };
        while store2.gets.load(AtomicOrdering::Relaxed) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        let query = {
            let source = source_of(&store2, &cache2, &meta2);
            let blocks = blocks.clone();
            tokio::spawn(
                async move { source.read_ranges_as(&blocks, ReadGranularity::Block).await },
            )
        };
        prime.await.unwrap().unwrap();
        query.await.unwrap().unwrap();
        let racing = store2.gets.load(AtomicOrdering::Relaxed);

        assert_eq!(
            (concurrent_primes, warm_prime, racing),
            (1, 0, 1),
            "(concurrent primes, prime of cached blocks, prime racing a query)"
        );
    }

    #[tokio::test]
    async fn warm_block_reads_survive_a_hybrid_restart_as_spans() {
        let directory = tempfile::tempdir().unwrap();
        let config = hybrid_config(directory.path());
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = ObjectPath::from("objects/warm");
        let body = Bytes::from(
            (0..1024 * 1024u32)
                .map(|value| (value % 241) as u8)
                .collect::<Vec<_>>(),
        );
        store
            .put(&location, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();
        // Blocks below the device floor: on their own they live in memory
        // only and are gone after a restart.
        let blocks: Vec<Range<u64>> = (0..32u64)
            .map(|i| 50_000 + i * 2_000..50_000 + (i + 1) * 2_000)
            .collect();

        let cache = ImmutableRangeCache::open(config.clone()).await.unwrap();
        let source = PinnedObjectRangeSource::from_meta_with_cache(
            store.clone(),
            meta.clone(),
            Some(cache.clone()),
        )
        .unwrap();
        source.read_blocks_warm(&blocks).await.unwrap();
        assert!(source.stats().remote_requests > 0);
        cache.close().await.unwrap();
        drop(source);
        drop(cache);

        let reopened = ImmutableRangeCache::open(config).await.unwrap();
        let source =
            PinnedObjectRangeSource::from_meta_with_cache(store, meta, Some(reopened)).unwrap();
        let again = source.read_blocks_warm(&blocks).await.unwrap();
        for (range, bytes) in blocks.iter().zip(&again) {
            assert_eq!(bytes, &body.slice(range.start as usize..range.end as usize));
        }
        assert_eq!(
            source.stats().remote_requests,
            0,
            "the warm-up span is read back from the device"
        );
        // And its blocks are now exact entries again.
        source.read_blocks_coalesced(&blocks).await.unwrap();
        assert_eq!(source.stats().remote_requests, 0);
    }

    #[tokio::test]
    async fn create_only_source_supports_backends_without_generation_metadata() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = ObjectPath::from("immutable/uuid-sidecar");
        let body = Bytes::from_static(b"0123456789abcdef");
        store
            .put(&location, PutPayload::from_bytes(body.clone()))
            .await
            .unwrap();
        let mut meta = store.head(&location).await.unwrap();
        meta.e_tag = None;
        meta.version = None;

        assert!(
            PinnedObjectRangeSource::from_meta(store.clone(), meta.clone())
                .await
                .is_err(),
            "mutable-path construction must still require a remote generation pin"
        );
        let source = PinnedObjectRangeSource::from_create_only_meta(store, meta)
            .await
            .unwrap();
        assert_eq!(source.read_range(3..11).await.unwrap(), body.slice(3..11));
        assert_eq!(source.generation(), &PinnedObjectGeneration::ImmutablePath);
    }

    /// An inferred pin has no backend generation and no remote precondition,
    /// so the shared cache — whose key would collapse to path+range — must
    /// never be consulted. Pass-through reads make a violated create-only
    /// assumption observable instead of serving a stale collision.
    #[tokio::test]
    async fn inferred_immutable_pin_is_never_cached() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = ObjectPath::from(format!("immutable/{}/inferred-pin", uuid::Uuid::now_v7()));
        let first = Bytes::from_static(b"first-generation");
        store
            .put(&location, PutPayload::from_bytes(first.clone()))
            .await
            .unwrap();
        let mut meta = store.head(&location).await.unwrap();
        meta.e_tag = None;
        meta.version = None;

        let source = PinnedObjectRangeSource::from_create_only_meta(store.clone(), meta)
            .await
            .unwrap();
        assert_eq!(source.generation(), &PinnedObjectGeneration::ImmutablePath);
        assert!(
            !source.has_range_cache(),
            "inferred immutability must refuse the shared range cache"
        );
        assert_eq!(source.read_range(0..16).await.unwrap(), first);

        // Same store, same path, same length: only pass-through reads can
        // observe the replacement. A cached inferred pin would serve `first`.
        let second = Bytes::from_static(b"other-generation");
        assert_eq!(second.len(), first.len());
        store
            .put(&location, PutPayload::from_bytes(second.clone()))
            .await
            .unwrap();
        assert_eq!(source.read_range(0..16).await.unwrap(), second);
    }

    /// Simulates a FUSE-backed local filesystem whose stat-derived ETag has
    /// churned between HEAD and GET for an unmodified file: `head` reports
    /// one tag, data reads enforce another and reject any other `If-Match`
    /// with `Precondition`, exactly as `LocalFileSystem` does. Every data
    /// read's `If-Match` option is recorded.
    #[derive(Debug)]
    struct ChurnedEtagStore {
        inner: Arc<dyn ObjectStore>,
        head_etag: &'static str,
        current_etag: &'static str,
        seen_if_match: std::sync::Mutex<Vec<Option<String>>>,
    }

    impl ChurnedEtagStore {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: Arc::new(InMemory::new()),
                head_etag: "etag-at-head",
                current_etag: "etag-after-fuse-churn",
                seen_if_match: std::sync::Mutex::new(Vec::new()),
            })
        }
    }

    impl fmt::Display for ChurnedEtagStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "ChurnedEtagStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for ChurnedEtagStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if options.head {
                let mut result = self.inner.get_opts(location, options).await?;
                result.meta.e_tag = Some(self.head_etag.to_string());
                return Ok(result);
            }
            self.seen_if_match
                .lock()
                .unwrap()
                .push(options.if_match.clone());
            if let Some(condition) = options.if_match.as_deref() {
                if condition != self.current_etag {
                    return Err(object_store::Error::Precondition {
                        path: location.to_string(),
                        source: format!("{} does not match {condition}", self.current_etag).into(),
                    });
                }
            }
            // The inner InMemory etag matches neither synthetic tag; strip
            // the condition so it serves the (unchanged) bytes.
            let mut passthrough = options;
            passthrough.if_match = None;
            let mut result = self.inner.get_opts(location, passthrough).await?;
            result.meta.e_tag = Some(self.current_etag.to_string());
            Ok(result)
        }

        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectPath>> {
            self.inner.delete_stream(locations)
        }
    }

    /// Baseline contract for an UNMARKED store: the ETag from HEAD is pinned
    /// and a data read whose stat-derived ETag has since churned fails with
    /// `Precondition` — the failure mode marked stores exist to avoid.
    #[tokio::test]
    async fn unmarked_store_etag_pin_fails_when_the_stat_etag_churns() {
        let spy = ChurnedEtagStore::new();
        let store: Arc<dyn ObjectStore> = spy.clone();
        let location = ObjectPath::from(format!("immutable/{}/unmarked", uuid::Uuid::now_v7()));
        let body = Bytes::from_static(b"0123456789abcdef");
        store
            .put(&location, PutPayload::from_bytes(body.clone()))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();
        assert_eq!(meta.e_tag.as_deref(), Some("etag-at-head"));

        let source = PinnedObjectRangeSource::from_create_only_meta(store, meta)
            .await
            .unwrap();
        assert_eq!(
            source.generation(),
            &PinnedObjectGeneration::ETag("etag-at-head".into())
        );
        let error = source.read_range(0..16).await.unwrap_err();
        // With the shared range cache enabled (on by default), the store's
        // Precondition error surfaces wrapped in the fetch pipeline's
        // Generic error — assert the CAUSE, not the outermost variant.
        assert!(
            format!("{error:?}").contains("precondition"),
            "expected a Precondition failure in the chain, got {error:?}"
        );
        let seen = spy.seen_if_match.lock().unwrap().clone();
        assert_eq!(seen, vec![Some("etag-at-head".to_string())]);
    }

    /// The same churned store, registered create-only: the pin degrades to
    /// the immutable path, no `If-Match` reaches the store, and the read
    /// succeeds despite the churned ETag.
    #[tokio::test]
    async fn marked_store_reads_without_if_match_despite_churned_etag() {
        let spy = ChurnedEtagStore::new();
        let store: Arc<dyn ObjectStore> = spy.clone();
        mark_store_paths_immutable(&store);
        let location = ObjectPath::from(format!("immutable/{}/marked", uuid::Uuid::now_v7()));
        let body = Bytes::from_static(b"0123456789abcdef");
        store
            .put(&location, PutPayload::from_bytes(body.clone()))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();
        assert_eq!(meta.e_tag.as_deref(), Some("etag-at-head"));

        let source = PinnedObjectRangeSource::from_create_only_meta(store, meta)
            .await
            .unwrap();
        assert_eq!(source.generation(), &PinnedObjectGeneration::ImmutablePath);
        assert_eq!(source.read_range(0..16).await.unwrap(), body);
        let seen = spy.seen_if_match.lock().unwrap().clone();
        assert_eq!(seen, vec![None::<String>]);
    }

    /// Foyer joins concurrent callers of one key into a single in-flight
    /// fetch and runs the fetch a joiner brought with the leader's context.
    /// A plain hybrid lookup and a memory-tier read-through carry different
    /// context types, so a range below the device floor must never reach
    /// Foyer through both: a lookup whose device probe misses while a
    /// read-through of the same range waits would otherwise panic.
    #[tokio::test]
    async fn a_lookup_and_a_read_through_of_one_memory_range_share_a_fetch() {
        let directory = tempfile::tempdir().unwrap();
        let cache = ImmutableRangeCache::open(hybrid_config(directory.path()))
            .await
            .unwrap();
        assert!(cache.is_hybrid());
        for round in 0..64u64 {
            let key =
                ImmutableRangeKey::new("objects/small", "etag", round * 1024..(round + 1) * 1024)
                    .unwrap();
            assert!(cache.memory_only(1024));
            // Start the lookup, then the read-through, before either finishes.
            let mut lookup = Box::pin(cache.get_key(&key));
            let first = futures::poll!(&mut lookup);
            let fetch = cache.get_or_fetch_key(&key, move || async move {
                tokio::task::yield_now().await;
                Ok::<_, anyhow::Error>(Bytes::from(vec![round as u8; 1024]))
            });
            let mut fetch = Box::pin(fetch);
            let _ = futures::poll!(&mut fetch);
            let looked_up = match first {
                std::task::Poll::Ready(found) => found.unwrap(),
                std::task::Poll::Pending => lookup.await.unwrap(),
            };
            let fetched = fetch.await.unwrap();
            assert_eq!(fetched, Bytes::from(vec![round as u8; 1024]));
            if let Some(found) = looked_up {
                assert_eq!(found, fetched);
            }
        }
        cache.close().await.unwrap();
    }

    /// Many tasks look up and read through overlapping ranges on both sides
    /// of the device floor of one cache, with removals keeping the ranges
    /// cold and a small memory tier evicting. Every read returns the
    /// authoritative bytes and no task panics.
    async fn stress_lookups_and_read_throughs(cache: ImmutableRangeCache) {
        const TASKS: u64 = 32;
        const ROUNDS: u64 = 1_000;
        const KEYS: u64 = 8;
        // 1 KiB ranges stay in memory; 32 KiB ranges may reach a device.
        let ranges: Vec<Range<u64>> = (0..KEYS)
            .map(|i| {
                let len = if i % 2 == 0 { 1024 } else { 32 * 1024 };
                i * 65_536..i * 65_536 + len
            })
            .collect();
        let body = |range: &Range<u64>| {
            Bytes::from(vec![
                (range.start / 65_536) as u8 + 1;
                (range.end - range.start) as usize
            ])
        };
        let tasks: Vec<_> = (0..TASKS)
            .map(|task| {
                let cache = cache.clone();
                let ranges = ranges.clone();
                tokio::spawn(async move {
                    for round in 0..ROUNDS {
                        let range = ranges[((task + round) % KEYS) as usize].clone();
                        let expected = body(&range);
                        let key =
                            ImmutableRangeKey::new("objects/mixed", "etag", range.clone()).unwrap();
                        match (task * 7 + round) % 5 {
                            0 | 1 => {
                                if let Some(found) = cache.get_key(&key).await.unwrap() {
                                    assert_eq!(found, expected);
                                }
                            }
                            2 | 3 => {
                                let value = expected.clone();
                                let fetched = cache
                                    .get_or_fetch_key(&key, move || async move {
                                        tokio::task::yield_now().await;
                                        Ok::<_, anyhow::Error>(value)
                                    })
                                    .await
                                    .unwrap();
                                assert_eq!(fetched, expected);
                            }
                            _ => {
                                cache.remove("objects/mixed", "etag", range).unwrap();
                            }
                        }
                        if round % 16 == 0 {
                            tokio::task::yield_now().await;
                        }
                    }
                })
            })
            .collect();
        for task in tasks {
            task.await.expect("no range-cache caller panics");
        }
        cache.close().await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_lookups_and_read_throughs_on_both_tiers_never_panic() {
        let directory = tempfile::tempdir().unwrap();
        let cache = ImmutableRangeCache::open(hybrid_config(directory.path()))
            .await
            .unwrap();
        assert!(cache.memory_only(1024) && !cache.memory_only(32 * 1024));
        stress_lookups_and_read_throughs(cache).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_lookups_and_read_throughs_in_memory_never_panic() {
        let cache = ImmutableRangeCache::open(memory_config(256 * 1024))
            .await
            .unwrap();
        assert!(!cache.is_hybrid());
        stress_lookups_and_read_throughs(cache).await;
    }

    #[tokio::test]
    async fn hybrid_cache_recovers_range_from_disk_after_restart() {
        let directory = tempfile::tempdir().unwrap();
        let config = hybrid_config(directory.path());
        let value = Bytes::from(vec![9; 32 * 1024]);

        let cache = ImmutableRangeCache::open(config.clone()).await.unwrap();
        assert!(cache.is_hybrid());
        assert_eq!(
            cache.memory_capacity_bytes()
                + cache.write_buffer_reservation_bytes()
                + cache.disk_index_estimate_bytes(),
            cache.ram_budget_bytes()
        );
        // Entries below the device floor are cached in memory only: tiny
        // persistent entries would invalidate the disk-index RAM bound.
        assert!(cache
            .insert(
                "objects/tiny",
                "etag-tiny",
                0..1024,
                Bytes::from(vec![1; 1024])
            )
            .unwrap());
        assert_eq!(
            cache
                .get("objects/tiny", "etag-tiny", 0..1024)
                .await
                .unwrap()
                .map(|bytes| bytes.len()),
            Some(1024)
        );
        assert!(cache
            .insert(
                "objects/a",
                "etag-a",
                100..(100 + value.len() as u64),
                value.clone()
            )
            .unwrap());
        cache.close().await.unwrap();
        drop(cache);

        let reopened = ImmutableRangeCache::open(config).await.unwrap();
        let got = reopened
            .get("objects/a", "etag-a", 100..(100 + value.len() as u64))
            .await
            .unwrap();
        assert_eq!(got, Some(value));
        assert_eq!(reopened.stats().disk_hits, 1);
        assert_eq!(
            reopened
                .get("objects/tiny", "etag-tiny", 0..1024)
                .await
                .unwrap(),
            None,
            "a memory-only entry never reached the device"
        );
        assert!(reopened.memory_usage_bytes() <= reopened.memory_capacity_bytes());
        reopened.close().await.unwrap();
    }

    /// One read-through of a device-sized key and then many RAM hits of it,
    /// with the given device behaviour. Returns the device's written bytes
    /// after a flushing close.
    async fn device_writes_after_repeated_hits(
        device: DeviceTierOptions,
    ) -> (usize, DeviceTierStats) {
        const HITS: usize = 100;
        let directory = tempfile::tempdir().unwrap();
        let mut config = hybrid_config(directory.path());
        config.device = device;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        let value = Bytes::from(vec![7u8; 32 * 1024]);
        assert!(!cache.memory_only(value.len()));
        let key = ImmutableRangeKey::new("objects/hot", "etag-hot", 0..value.len() as u64).unwrap();
        for _ in 0..=HITS {
            let fetched = {
                let value = value.clone();
                cache
                    .get_or_fetch_key(&key, move || async move { Ok::<_, anyhow::Error>(value) })
                    .await
                    .unwrap()
            };
            assert_eq!(fetched, value);
            // Let the flusher drain whatever a hit enqueued.
            tokio::task::yield_now().await;
        }
        let stats = cache.stats();
        assert_eq!((stats.misses, stats.memory_hits), (1, HITS as u64));
        cache.close().await.unwrap();
        (cache.disk_write_bytes(), cache.device_stats())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ram_hits_of_a_device_entry_do_not_rewrite_it() {
        let entry = 32 * 1024 + 2 * PAGE_BYTES;
        let (written, device) =
            device_writes_after_repeated_hits(DeviceTierOptions::default()).await;
        assert!(written > 0, "the read-through miss reaches the device");
        assert!(
            written < 2 * entry,
            "one read-through and 100 hits wrote {written} bytes to the device"
        );
        assert_eq!(device.disk_eligible_bytes, 32 * 1024);
        assert_eq!(device.memory_first_hits, 100);

        // The 3.5.4 read-through enqueues every hit again.
        let (written, device) = device_writes_after_repeated_hits(DeviceTierOptions::v354()).await;
        assert!(
            written >= 2 * entry,
            "3.5.4 rewrites a hot entry on its hits: {written} bytes"
        );
        assert_eq!(device.memory_first_hits, 0);
    }

    /// A directory on the crate's own filesystem (a disk in CI and on dev
    /// hosts), unlike `/tmp`, which is often a tmpfs.
    fn disk_tempdir() -> tempfile::TempDir {
        tempfile::Builder::new()
            .prefix(".range-cache-test-")
            .tempdir_in(env!("CARGO_MANIFEST_DIR"))
            .unwrap()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn direct_io_probe_accepts_a_disk_directory_and_never_errors_on_tmpfs() {
        let disk = disk_tempdir();
        probe_direct_io(disk.path()).expect("a disk filesystem takes aligned O_DIRECT I/O");
        assert!(
            !disk.path().join(DIRECT_IO_PROBE_FILE).exists(),
            "the probe cleans up"
        );
        // tmpfs takes O_DIRECT since Linux 6.6 only; Auto must open either way.
        let shm = std::path::Path::new("/dev/shm");
        if shm.is_dir() {
            if let Ok(dir) = tempfile::tempdir_in(shm) {
                let resolved =
                    resolve_direct_io(dir.path(), DirectIoMode::Auto, open_block_file_direct);
                assert!(resolved.is_ok(), "auto never fails: {resolved:?}");
            }
        }
    }

    #[tokio::test]
    async fn direct_io_cache_round_trips_an_entry_across_reopen() {
        let directory = disk_tempdir();
        let config = hybrid_config(directory.path());
        assert_eq!(config.device.direct_io, DirectIoMode::Auto);
        let value = Bytes::from(
            (0..40 * 1024u32)
                .map(|v| (v % 253) as u8)
                .collect::<Vec<_>>(),
        );
        let range = 4096..4096 + value.len() as u64;

        let cache = ImmutableRangeCache::open(config.clone()).await.unwrap();
        assert_eq!(cache.direct_io(), cfg!(target_os = "linux"));
        assert!(cache
            .insert("objects/direct", "etag-d", range.clone(), value.clone())
            .unwrap());
        cache.close().await.unwrap();
        drop(cache);

        let reopened = ImmutableRangeCache::open(config).await.unwrap();
        assert_eq!(reopened.direct_io(), cfg!(target_os = "linux"));
        let got = reopened
            .get("objects/direct", "etag-d", range)
            .await
            .unwrap();
        assert_eq!(got, Some(value), "read back from the device");
        assert_eq!(reopened.stats().disk_hits, 1);
        reopened.close().await.unwrap();
    }

    #[tokio::test]
    async fn direct_io_off_keeps_the_buffered_device() {
        let directory = disk_tempdir();
        let mut config = hybrid_config(directory.path());
        config.device.direct_io = DirectIoMode::Off;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        assert!(!cache.direct_io());
        assert!(!cache.device_stats().direct_io);
        cache.close().await.unwrap();
    }

    #[test]
    fn block_files_the_process_cannot_open_directly_are_discarded() {
        let directory = disk_tempdir();
        let own = directory
            .path()
            .join(format!("{FOYER_BLOCK_FILE_PREFIX}00000000"));
        let foreign = directory
            .path()
            .join(format!("{FOYER_BLOCK_FILE_PREFIX}00000001"));
        let unrelated = directory.path().join("unrelated");
        for path in [&own, &foreign, &unrelated] {
            std::fs::write(path, vec![0u8; PAGE_BYTES]).unwrap();
        }
        // Stands in for O_NOATIME on a file owned by another uid (EPERM),
        // which an unprivileged test cannot create.
        let opener = |path: &Path| {
            if path == foreign.as_path() {
                Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
            } else {
                Ok(())
            }
        };
        let direct = resolve_direct_io(directory.path(), DirectIoMode::Auto, opener).unwrap();
        assert_eq!(direct, cfg!(target_os = "linux"));
        assert!(own.exists() && unrelated.exists());
        assert!(!foreign.exists(), "the unusable block file is discarded");

        // Any other refusal keeps the page cache under auto and fails under on.
        let refusing = |_: &Path| Err(std::io::Error::from(std::io::ErrorKind::InvalidInput));
        assert!(!resolve_direct_io(directory.path(), DirectIoMode::Auto, refusing).unwrap());
        assert!(resolve_direct_io(directory.path(), DirectIoMode::On, refusing).is_err());
        assert!(own.exists(), "a refusal never deletes a usable cache");
        // Off never looks.
        assert!(!resolve_direct_io(directory.path(), DirectIoMode::Off, refusing).unwrap());
    }

    #[test]
    fn an_nvme_capacity_the_ram_budget_cannot_index_is_lowered() {
        let directory = tempfile::tempdir().unwrap();
        let mut config = hybrid_config(directory.path());
        // 2 MiB of RAM cannot index 64 GiB of 16 KiB entries.
        config.disk_capacity_bytes = 64 * 1024 * 1024 * 1024;
        assert!(config.validate().is_err());
        let requested = config.clamp_disk_capacity_to_index_room();
        assert_eq!(requested, Some(64 * 1024 * 1024 * 1024));
        config.validate().expect("the lowered capacity is valid");
        let reserved = config.write_buffer_reservation_bytes() + config.disk_index_estimate_bytes();
        assert!(
            reserved <= config.ram_budget_bytes / 2,
            "{reserved} of {}",
            config.ram_budget_bytes
        );
        assert!(config.disk_capacity_bytes >= 8 * config.block_size_bytes);

        // A capacity that fits is never touched.
        let mut fits = hybrid_config(directory.path());
        let before = fits.clone();
        assert_eq!(fits.clamp_disk_capacity_to_index_room(), None);
        assert_eq!(fits, before);

        // A budget too small for any device stays invalid (RAM only).
        let mut tiny = hybrid_config(directory.path());
        tiny.ram_budget_bytes = 2 * tiny.write_buffer_bytes + 64 * 1024;
        tiny.disk_capacity_bytes = 1 << 40;
        assert_eq!(tiny.clamp_disk_capacity_to_index_room(), None);
        assert!(tiny.validate().is_err());
    }

    /// 3.8: a capacity whose full-device index would take more than half of
    /// the RAM budget is lowered to half, even when it would fit (3.7 left
    /// it), and the warning is the only effect on one that already fits.
    #[test]
    fn a_full_device_index_takes_at_most_half_of_the_ram_budget() {
        let directory = tempfile::tempdir().unwrap();
        let mut config = hybrid_config(directory.path());
        // 2 MiB budget, 512 KiB of write buffers: 160 MiB of 16 KiB entries
        // index into 1.3 MiB, which fits (3.7 kept it) but is over half.
        config.disk_capacity_bytes = 160 * 1024 * 1024;
        config.validate().expect("fits the budget");
        let reserved = config.write_buffer_reservation_bytes() + config.disk_index_estimate_bytes();
        assert!(reserved > config.ram_budget_bytes / 2 && reserved < config.ram_budget_bytes);
        assert_eq!(
            config.clamp_disk_capacity_to_index_room(),
            Some(160 * 1024 * 1024)
        );
        let reserved = config.write_buffer_reservation_bytes() + config.disk_index_estimate_bytes();
        assert!(reserved <= config.ram_budget_bytes / 2, "{reserved}");
        config.validate().unwrap();
    }

    /// 3.8: the by-use reservation is 128 bytes per entry (or the measured
    /// tables) plus a quarter plus the headroom, never more than the
    /// full-device bound, which a device full of its smallest entries
    /// reaches; `full` (and 3.5.4's options) keep the bound.
    #[test]
    fn the_index_reservation_is_bounded_by_the_full_device_estimate() {
        let directory = tempfile::tempdir().unwrap();
        let mut config = hybrid_config(directory.path());
        config.disk_capacity_bytes = 1 << 30;
        config.index_reservation_headroom_bytes = 64 * 1024;
        let full = config.disk_index_estimate_bytes();
        let shards = FOYER_INDEX_SHARD_OVERHEAD_BYTES * FOYER_INDEXER_SHARDS;
        assert_eq!(config.index_reservation_for(0, 0), 64 * 1024 + shards);
        assert_eq!(
            config.index_reservation_for(100, 0),
            100 * 128 + 100 * 128 / 4 + 64 * 1024 + shards
        );
        // Tables larger than 128 bytes per entry are what is reserved.
        assert_eq!(
            config.index_reservation_for(100, 1 << 20),
            (1 << 20) + (1 << 18) + 64 * 1024 + shards
        );
        // A device full of minimum-size entries reserves the full bound,
        // and no count ever reserves more.
        let device_full = config.disk_capacity_bytes / config.disk_min_entry_bytes();
        assert_eq!(config.index_reservation_for(device_full, 0), full);
        assert_eq!(config.index_reservation_for(usize::MAX, usize::MAX), full);
        assert!(config.memory_capacity_with_index(64 * 1024) > config.memory_capacity_bytes());
        assert_eq!(
            config.memory_capacity_with_index(full),
            config.memory_capacity_bytes()
        );
        for options in [
            DeviceTierOptions {
                index_reservation_by_use: false,
                ..DeviceTierOptions::default()
            },
            DeviceTierOptions::v354(),
        ] {
            config.device = options;
            assert_eq!(config.index_reservation_for(0, 0), full);
        }
    }

    /// 3.8: an open hybrid cache reserves for the index what the device
    /// holds, so its RAM tier starts near the whole budget, and the
    /// reservation (and with it the RAM tier) follows the entries written
    /// to the device, up to the full-device bound.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_index_reservation_follows_what_the_device_holds() {
        let directory = disk_tempdir();
        let mut config = hybrid_config(directory.path());
        // 16 MiB budget, 128 MiB device of 4 KiB entries: a 4 MiB full
        // index bound, so 3.7 kept about 11.4 MiB of RAM pages.
        config.ram_budget_bytes = 16 * 1024 * 1024;
        config.disk_capacity_bytes = 128 * 1024 * 1024;
        config.device_min_entry_bytes = 4096;
        config.device.preallocate = false;
        config.index_reservation_headroom_bytes = 64 * 1024;
        let full = config.disk_index_estimate_bytes();
        let fixed_tier = config.memory_capacity_bytes();
        let cache = ImmutableRangeCache::open(config.clone()).await.unwrap();
        let RangeCacheBackend::Hybrid(hybrid) = &cache.cache else {
            panic!("a hybrid cache");
        };
        let reserved = cache.disk_index_estimate_bytes();
        assert!(reserved < 256 * 1024, "empty device reserves {reserved}");
        assert_eq!(cache.disk_index_full_estimate_bytes(), full);
        assert_eq!(
            cache.memory_capacity_bytes(),
            config.memory_capacity_with_index(reserved)
        );
        assert!(cache.memory_capacity_bytes() > fixed_tier + 3 * 1024 * 1024);
        // The RAM tier really holds more than 3.7's (Foyer's `capacity()`
        // keeps reporting the build-time value after a resize, so fill it).
        let fill = |cache: &ImmutableRangeCache, salt: &str| {
            for i in 0..(24 * 1024 / 2) as u64 {
                cache
                    .insert(
                        "objects/fill",
                        salt,
                        i * 2048..(i + 1) * 2048,
                        Bytes::from(vec![7u8; 2048]),
                    )
                    .unwrap();
            }
        };
        fill(&cache, "a");
        let usage = cache.memory_usage_bytes();
        assert!(
            usage > fixed_tier && usage <= cache.memory_capacity_bytes(),
            "{usage} resident, 3.7 tier {fixed_tier}, tier {}",
            cache.memory_capacity_bytes()
        );

        // Write 4 KiB entries to the device, a batch at a time (a burst
        // larger than the submit queue is dropped by design).
        let mut written = 0u64;
        for batch in 0..60u64 {
            for i in 0..32u64 {
                let start = (batch * 32 + i) * 4096;
                cache
                    .insert_disk_only(
                        "objects/index",
                        "v1",
                        start..start + 4096,
                        Bytes::from(vec![(i % 251) as u8; 4096]),
                    )
                    .unwrap();
                written += 1;
            }
            tokio::time::timeout(Duration::from_secs(20), hybrid.storage().wait())
                .await
                .expect("the device flushed");
        }
        cache.refresh_index_reservation(true);
        let (entries, heap) = cache.disk_index_usage();
        assert!(
            entries as u64 > written / 2 && entries as u64 <= written,
            "{entries} of {written} entries indexed"
        );
        let grown = cache.disk_index_estimate_bytes();
        assert_eq!(grown, config.index_reservation_for(entries, heap));
        assert!(grown >= entries * FOYER_INDEX_BYTES_PER_ENTRY && grown <= full);
        assert!(grown > reserved);
        assert_eq!(
            cache.memory_capacity_bytes(),
            config.memory_capacity_with_index(grown)
        );
        fill(&cache, "b");
        assert!(cache.memory_usage_bytes() <= cache.memory_capacity_bytes());
        // The rate limit keeps a second refresh from running at once.
        let resizes = cache.index.resizes.load(Ordering::Relaxed);
        cache.refresh_index_reservation(false);
        assert_eq!(cache.index.resizes.load(Ordering::Relaxed), resizes);
        cache.close().await.unwrap();

        // `full` keeps 3.7's fixed reservation.
        let directory = disk_tempdir();
        let mut fixed = config.clone();
        fixed.disk_path = Some(directory.path().to_path_buf());
        fixed.device.index_reservation_by_use = false;
        let cache = ImmutableRangeCache::open(fixed).await.unwrap();
        assert_eq!(cache.disk_index_estimate_bytes(), full);
        assert_eq!(cache.memory_capacity_bytes(), fixed_tier);
        cache.close().await.unwrap();
    }

    #[test]
    fn extents_are_aligned_and_the_last_one_takes_the_tail() {
        const K: u64 = 1024;
        let mut config = RangeCacheConfig::hybrid(64 << 20, "/nonexistent", 1 << 30);
        config.max_entry_bytes = 1 << 20;
        config.page_size_bytes = 256 * 1024;
        config.write_buffer_bytes = 4 << 20;
        assert_eq!(config.disk_min_entry_bytes(), 64 * 1024);
        assert_eq!(config.extent_unit_bytes(), 64 * 1024);
        let size = 1000 * K;
        // Fixed offsets: every byte of an extent maps to the same one.
        assert_eq!(config.extent_at(0, size), Some(0..64 * K));
        assert_eq!(config.extent_at(64 * K - 1, size), Some(0..64 * K));
        assert_eq!(config.extent_at(64 * K, size), Some(64 * K..128 * K));
        // 1000 KiB = 15 whole extents and a 40 KiB tail, which the last
        // extent takes: 896..1000 KiB.
        assert_eq!(config.extent_at(900 * K, size), Some(896 * K..size));
        assert_eq!(config.extent_at(960 * K, size), Some(896 * K..size));
        assert_eq!(config.extent_at(size, size), None);
        // An object shorter than one extent has none.
        assert_eq!(config.extent_at(0, 63 * K), None);
        assert_eq!(config.extent_at(0, 64 * K), Some(0..64 * K));
        // A tail extent the device cannot take (above its largest entry) is
        // not an extent.
        config.max_entry_bytes = 100 * 1024;
        assert_eq!(config.extent_at(900 * K, size), None);
        assert_eq!(config.extent_at(800 * K, size), Some(768 * K..832 * K));
        // A larger configured extent; never below the smallest device entry.
        config.max_entry_bytes = 1 << 20;
        config.device.extent_bytes = 256 * 1024;
        assert_eq!(config.extent_at(300 * K, size), Some(256 * K..512 * K));
        config.device.extent_bytes = 4 * 1024;
        assert_eq!(config.extent_unit_bytes(), 64 * 1024);
        // 3.5.4 had no extents.
        assert!(!DeviceTierOptions::v354().small_entry_extents);
        assert!(DeviceTierOptions::default().small_entry_extents);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_small_read_across_an_extent_boundary_uses_both_extents() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = hybrid_config(dir.path());
        config.device.extent_bytes = 16 * 1024;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        assert!(cache.extents_enabled());
        let size = 100 * 1024;
        let pair = cache.extents_for(&(16 * 1024 - 10..16 * 1024 + 10), size);
        assert_eq!(pair, Some((0..16 * 1024, Some(16 * 1024..32 * 1024))));
        assert_eq!(
            cache.extents_for(&(1000..2000), size),
            Some((0..16 * 1024, None))
        );
        // The 4 KiB tail belongs to the last extent (80..100 KiB).
        assert_eq!(
            cache.extents_for(&(99 * 1024..100 * 1024), size),
            Some((80 * 1024..100 * 1024, None))
        );
        // A device-sized read is its own device entry.
        assert_eq!(cache.extents_for(&(0..16 * 1024), size), None);
        cache.close().await.unwrap();
    }

    #[test]
    fn range_cache_eviction_parses_its_spellings() {
        assert_eq!(
            RangeCacheEviction::parse(" S3FIFO "),
            Some(RangeCacheEviction::S3Fifo)
        );
        assert_eq!(
            RangeCacheEviction::parse("s3-fifo"),
            Some(RangeCacheEviction::S3Fifo)
        );
        assert_eq!(
            RangeCacheEviction::parse("lru"),
            Some(RangeCacheEviction::Lru)
        );
        assert_eq!(
            RangeCacheEviction::parse(" Auto "),
            Some(RangeCacheEviction::Auto)
        );
        assert_eq!(RangeCacheEviction::parse("lfu"), None);
        for eviction in [
            RangeCacheEviction::Auto,
            RangeCacheEviction::Lru,
            RangeCacheEviction::S3Fifo,
        ] {
            assert_eq!(RangeCacheEviction::parse(eviction.as_str()), Some(eviction));
        }
    }

    /// By default a RAM tier below `S3FIFO_MIN_RAM_TIER_BYTES` in front of
    /// a local store (or an unknown one) evicts with LRU (3.7; S3-FIFO's
    /// eviction under the shard lock made a 1 GiB engine's vector searches
    /// slower than 3.7), a larger one with S3-FIFO; an explicit policy is
    /// kept whatever the size.
    #[tokio::test]
    async fn default_eviction_follows_the_ram_tier_size() {
        assert_eq!(DEFAULT_RANGE_CACHE_EVICTION, RangeCacheEviction::Auto);
        assert_eq!(
            RangeCacheConfig::memory_only(64 * 1024 * 1024).eviction,
            RangeCacheEviction::Auto
        );
        let auto = RangeCacheEviction::Auto;
        for store in [StoreLocality::Local, StoreLocality::Unknown] {
            assert_eq!(
                auto.resolve(40 * 1024 * 1024, store),
                RangeCacheEviction::Lru
            );
            assert_eq!(
                auto.resolve(S3FIFO_MIN_RAM_TIER_BYTES - 1, store),
                RangeCacheEviction::Lru
            );
            assert_eq!(
                auto.resolve(S3FIFO_MIN_RAM_TIER_BYTES, store),
                RangeCacheEviction::S3Fifo
            );
        }
        for size in [1024 * 1024, S3FIFO_MIN_RAM_TIER_BYTES] {
            for store in [
                StoreLocality::Local,
                StoreLocality::Remote,
                StoreLocality::Unknown,
            ] {
                for eviction in [RangeCacheEviction::Lru, RangeCacheEviction::S3Fifo] {
                    assert_eq!(eviction.resolve(size, store), eviction);
                }
            }
        }
        // The opened cache runs (and reports) the resolved policy.
        let mut config = memory_config(2 * 1024 * 1024);
        config.store = StoreLocality::Local;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        assert_eq!(cache.config().eviction, RangeCacheEviction::Lru);
        cache.close().await.unwrap();
        let mut config = memory_config(2 * 1024 * 1024);
        config.store = StoreLocality::Local;
        config.eviction = RangeCacheEviction::S3Fifo;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        assert_eq!(cache.config().eviction, RangeCacheEviction::S3Fifo);
        cache.close().await.unwrap();
    }

    /// In front of a remote object store the default is S3-FIFO at every
    /// tier size (a miss costs a request: S3-FIFO's higher hit ratio wins
    /// there); `lru` set explicitly still wins. The kind of store comes from
    /// the store's URI.
    #[tokio::test]
    async fn default_eviction_is_s3fifo_in_front_of_an_object_store() {
        let auto = RangeCacheEviction::Auto;
        for size in [
            1024 * 1024,
            40 * 1024 * 1024,
            S3FIFO_MIN_RAM_TIER_BYTES - 1,
            S3FIFO_MIN_RAM_TIER_BYTES,
            4 * S3FIFO_MIN_RAM_TIER_BYTES,
        ] {
            assert_eq!(
                auto.resolve(size, StoreLocality::Remote),
                RangeCacheEviction::S3Fifo,
                "{size}"
            );
            assert_eq!(
                RangeCacheEviction::Lru.resolve(size, StoreLocality::Remote),
                RangeCacheEviction::Lru
            );
        }
        let mut config = memory_config(2 * 1024 * 1024);
        config.store = StoreLocality::Remote;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        assert_eq!(cache.config().eviction, RangeCacheEviction::S3Fifo);
        cache.close().await.unwrap();
        let mut config = memory_config(2 * 1024 * 1024);
        config.store = StoreLocality::Remote;
        config.eviction = RangeCacheEviction::Lru;
        let cache = ImmutableRangeCache::open(config).await.unwrap();
        assert_eq!(cache.config().eviction, RangeCacheEviction::Lru);
        cache.close().await.unwrap();

        for (uri, kind) in [
            ("s3://bucket/prefix?ns=t", StoreLocality::Remote),
            ("S3://bucket?ns=t", StoreLocality::Remote),
            ("gs://bucket?ns=t", StoreLocality::Remote),
            ("az://account/container?ns=t", StoreLocality::Remote),
            ("file:///data?ns=t", StoreLocality::Local),
            ("memory://t", StoreLocality::Local),
            ("ftp://elsewhere", StoreLocality::Unknown),
            ("not a uri", StoreLocality::Unknown),
        ] {
            assert_eq!(StoreLocality::of_uri(uri), kind, "{uri}");
        }
    }

    /// Both RAM-tier policies keep the weight bound and serve hits, and the
    /// tier never has a shard smaller than its largest entry.
    #[tokio::test]
    async fn both_eviction_policies_bound_the_ram_tier() {
        for eviction in [RangeCacheEviction::Lru, RangeCacheEviction::S3Fifo] {
            let mut config = memory_config(2 * 1024 * 1024);
            config.eviction = eviction;
            config.max_entry_bytes = 64 * 1024;
            config.page_size_bytes = 64 * 1024;
            let cache = ImmutableRangeCache::open(config).await.unwrap();
            for round in 0..3u64 {
                for i in 0..64u64 {
                    let range = i * 65_536..(i + 1) * 65_536;
                    let value = Bytes::from(vec![(i % 251) as u8; 65_536]);
                    let fetched = cache
                        .get_or_fetch("objects/evict", "v1", range, move || async move {
                            Ok::<_, anyhow::Error>(value)
                        })
                        .await
                        .unwrap();
                    assert_eq!(fetched[0], (i % 251) as u8, "{eviction:?} round {round}");
                }
                assert!(
                    cache.memory_usage_bytes() <= cache.memory_capacity_bytes(),
                    "{eviction:?}: {} > {}",
                    cache.memory_usage_bytes(),
                    cache.memory_capacity_bytes()
                );
            }
            // A small working set read again is served from RAM.
            let before = cache.stats().memory_hits;
            for _ in 0..4 {
                for i in 0..4u64 {
                    cache
                        .get_or_fetch(
                            "objects/evict",
                            "v1",
                            i * 65_536..(i + 1) * 65_536,
                            || async { Ok::<_, anyhow::Error>(Bytes::from(vec![0u8; 65_536])) },
                        )
                        .await
                        .unwrap();
                }
            }
            assert!(
                cache.stats().memory_hits >= before + 12,
                "{eviction:?}: {} hits",
                cache.stats().memory_hits - before
            );
        }
    }

    /// An NVMe directory that cannot be created, an invalid configuration
    /// and a directory held by another cache each open a RAM-only cache of
    /// the same budget, through which reads succeed.
    #[tokio::test]
    async fn an_unusable_nvme_tier_degrades_to_a_ram_only_cache() {
        let directory = tempfile::tempdir().unwrap();
        let blocker = directory.path().join("not-a-directory");
        std::fs::write(&blocker, b"x").unwrap();
        let unwritable = hybrid_config(&blocker.join("nvme"));
        let budget = unwritable.ram_budget_bytes;
        let busy_dir = directory.path().join("busy");
        let holder = ImmutableRangeCache::open(hybrid_config(&busy_dir))
            .await
            .unwrap();

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = ObjectPath::from("objects/degraded");
        let body = Bytes::from(
            (0..300 * 1024u32)
                .map(|v| (v % 239) as u8)
                .collect::<Vec<_>>(),
        );
        store
            .put(&location, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();

        for resolved in [
            Ok(Some(unwritable)),
            Err(RangeCacheError::Configuration(
                "NVMe path without a size".into(),
            )),
            Ok(Some(hybrid_config(&busy_dir))),
        ] {
            let (cache, degraded) = open_or_degrade(resolved, budget, false).await;
            assert!(degraded);
            let cache = cache.expect("a RAM-only cache");
            assert!(!cache.is_hybrid());
            assert_eq!(cache.ram_budget_bytes(), budget);
            let source = PinnedObjectRangeSource::from_meta_with_cache(
                store.clone(),
                meta.clone(),
                Some(cache.clone()),
            )
            .unwrap();
            let read = source.read_range(1000..200_000).await.unwrap();
            assert_eq!(read, body.slice(1000..200_000));
            source.read_range(1000..200_000).await.unwrap();
            assert!(cache.stats().memory_hits > 0, "the RAM tier serves");
        }
        holder.close().await.unwrap();

        let (cache, degraded) = open_or_degrade(Ok(None), budget, true).await;
        assert!(
            cache.is_none() && !degraded,
            "no configuration stays no cache"
        );
        let (cache, degraded) =
            open_or_degrade(Err(RangeCacheError::Configuration("bad".into())), 0, true).await;
        assert!(
            cache.is_none() && degraded,
            "a zero budget has nothing to fall back to"
        );
    }

    /// The RAM page tier each cloud plan's range share keeps with its NVMe
    /// device on (share ~34 % of NAMIDB_CACHE_MAX_BYTES), from the
    /// configuration alone: nothing is allocated.
    #[test]
    fn plan_sized_hybrid_configs_keep_most_of_the_ram_tier() {
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * MIB;
        let share = |cache_max: usize| cache_max / 100 * 34;
        let directory = tempfile::tempdir().unwrap();
        // (cache max, device, 3.5.4 RAM tier floor, 3.6 RAM tier floor)
        for (cache_max, device, v354_floor, v36_floor) in [
            (96 * MIB, GIB, 14 * MIB, 26 * MIB),
            (256 * MIB, 8 * GIB, 38 * MIB, 60 * MIB),
            (GIB, 32 * GIB, 250 * MIB, 250 * MIB),
            (1536 * MIB, 8 * GIB, 470 * MIB, 470 * MIB),
            // A deployment that adds a device's overhead back to the cache
            // max (about 112 MiB and 340 MiB with their devices): the RAM
            // tier then keeps what a RAM-only plan has.
            (112 * MIB, GIB, 0, 28 * MIB),
            (340 * MIB, 8 * GIB, 0, 72 * MIB),
        ] {
            let budget = share(cache_max);
            for (options, floor) in [
                (DeviceTierOptions::default(), v36_floor),
                (DeviceTierOptions::v354(), v354_floor),
            ] {
                let mut config =
                    RangeCacheConfig::hybrid_with(budget, directory.path(), device, options);
                config.key_namespace = "plan".into();
                config.validate().unwrap();
                let tier = config.memory_capacity_bytes();
                assert!(
                    tier >= floor,
                    "cache {cache_max} device {device} {options:?}: RAM tier {tier}"
                );
                assert!(config.write_buffer_bytes.is_multiple_of(PAGE_BYTES));
                assert!(config.disk_max_entry_bytes() <= config.max_entry_bytes);
                assert!(
                    config.disk_max_entry_bytes() + STORAGE_ENTRY_HEADROOM_BYTES
                        <= config.write_buffer_bytes
                        || !options.sized_buffers
                );
            }
            let v36 = RangeCacheConfig::hybrid(budget, directory.path(), device);
            let v354 = RangeCacheConfig::hybrid_with(
                budget,
                directory.path(),
                device,
                DeviceTierOptions::v354(),
            );
            assert!(v36.memory_capacity_bytes() >= v354.memory_capacity_bytes());
            assert_eq!(
                v354.write_buffer_bytes,
                align_down((budget / 4).min(16 * MIB), PAGE_BYTES)
            );
        }
        // Tiny budgets keep valid, aligned buffers.
        for budget in [64 * 1024, 1024 * 1024, 3 * MIB + 17] {
            let buffer = default_write_buffer_bytes(budget, true);
            assert!(buffer >= PAGE_BYTES && buffer.is_multiple_of(PAGE_BYTES));
            assert!(buffer.max(PAGE_BYTES) <= (budget / 4).max(PAGE_BYTES));
        }
    }

    /// An entry larger than a write buffer can take stays in memory (Foyer
    /// would drop it), while one that fits still reaches the device.
    #[tokio::test]
    async fn entries_above_the_write_buffer_never_reach_the_device() {
        let directory = tempfile::tempdir().unwrap();
        let mut config = hybrid_config(directory.path());
        config.write_buffer_bytes = 32 * 1024;
        assert_eq!(config.disk_max_entry_bytes(), 28 * 1024);
        let cache = ImmutableRangeCache::open(config.clone()).await.unwrap();
        assert!(cache.memory_only(30 * 1024) && !cache.memory_only(20 * 1024));
        let large = Bytes::from(vec![3u8; 30 * 1024]);
        let small = Bytes::from(vec![4u8; 20 * 1024]);
        assert!(cache.insert("objects/r", "e", 0..30 * 1024, large).unwrap());
        assert!(cache
            .insert("objects/r", "e", 0..20 * 1024, small.clone())
            .unwrap());
        cache.close().await.unwrap();
        drop(cache);
        let reopened = ImmutableRangeCache::open(config).await.unwrap();
        assert_eq!(
            reopened.get("objects/r", "e", 0..30 * 1024).await.unwrap(),
            None
        );
        assert_eq!(
            reopened.get("objects/r", "e", 0..20 * 1024).await.unwrap(),
            Some(small)
        );
        reopened.close().await.unwrap();
    }

    /// A persistent warm-up keeps its blocks in RAM but the span only on the
    /// device (3.5.4 kept both), and a span read back after a restart does
    /// not stay resident either.
    #[tokio::test]
    async fn persistent_warm_up_spans_live_on_the_device_only() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = ObjectPath::from("objects/warm-span");
        let body = Bytes::from(
            (0..512 * 1024u32)
                .map(|v| (v % 233) as u8)
                .collect::<Vec<_>>(),
        );
        store
            .put(&location, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();
        // 30 blocks of 2000 bytes: one 60,000-byte span, above the device floor.
        let blocks: Vec<Range<u64>> = (0..30u64)
            .map(|i| 10_000 + i * 2_000..10_000 + (i + 1) * 2_000)
            .collect();
        let block_bytes: usize = blocks.iter().map(|b| (b.end - b.start) as usize).sum();
        let resident_blocks = block_bytes + blocks.len() * STORAGE_KEY_BYTES;
        // 3.8 writes the two 64 KiB extents that hold the blocks, 3.7 the
        // span itself, 3.5.4 kept the span resident.
        let without_extents = DeviceTierOptions {
            small_entry_extents: false,
            ..DeviceTierOptions::default()
        };
        for (options, span_resident, device_entries) in [
            (DeviceTierOptions::default(), false, 2),
            (without_extents, false, 1),
            (DeviceTierOptions::v354(), true, 0),
        ] {
            let directory = tempfile::tempdir().unwrap();
            let mut config = hybrid_config(directory.path());
            config.device = options;
            // One RAM shard with room for every block and the span: with
            // several shards, which shard each key lands in follows the
            // store token (new for every run), and a shard holding the span
            // and some blocks could evict the span (seen once in a full
            // run: 63,060 bytes resident, the blocks without the span).
            config.memory_shards = 1;
            config.ram_budget_bytes = 4 * 1024 * 1024;
            assert!(config.memory_capacity_bytes() >= 2 * (resident_blocks + 60_000));
            let cache = ImmutableRangeCache::open(config.clone()).await.unwrap();
            let source = PinnedObjectRangeSource::from_meta_with_cache(
                store.clone(),
                meta.clone(),
                Some(cache.clone()),
            )
            .unwrap();
            let warm = source.read_blocks_warm(&blocks).await.unwrap();
            for (range, bytes) in blocks.iter().zip(&warm) {
                assert_eq!(bytes, &body.slice(range.start as usize..range.end as usize));
            }
            let usage = cache.memory_usage_bytes();
            if span_resident {
                assert!(usage >= resident_blocks + 60_000, "{options:?}: {usage}");
            } else {
                assert!(usage <= resident_blocks + 4096, "{options:?}: {usage}");
                assert_eq!(cache.device_stats().disk_only_inserts, device_entries);
            }
            cache.close().await.unwrap();
            drop(source);
            drop(cache);

            let reopened = ImmutableRangeCache::open(config).await.unwrap();
            let source = PinnedObjectRangeSource::from_meta_with_cache(
                store.clone(),
                meta.clone(),
                Some(reopened.clone()),
            )
            .unwrap();
            let again = source.read_blocks_warm(&blocks).await.unwrap();
            assert_eq!(again, warm);
            assert_eq!(
                source.stats().remote_requests,
                0,
                "{options:?}: read from the device"
            );
            let usage = reopened.memory_usage_bytes();
            if !span_resident {
                assert!(
                    usage <= resident_blocks + 4096,
                    "{options:?} after restart: {usage}"
                );
            }
            reopened.close().await.unwrap();
        }
    }

    /// Device-sized blocks evicted from RAM are found on the device by the
    /// concurrent probe, in any input order and with repeats, without a GET.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn coalesced_reads_probe_device_blocks_concurrently_in_order() {
        let directory = tempfile::tempdir().unwrap();
        let cache = ImmutableRangeCache::open(hybrid_config(directory.path()))
            .await
            .unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = ObjectPath::from("objects/probe");
        let body = Bytes::from(
            (0..2 * 1024 * 1024u32)
                .map(|v| (v % 229) as u8)
                .collect::<Vec<_>>(),
        );
        store
            .put(&location, PutPayload::from(body.clone()))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();
        let source =
            PinnedObjectRangeSource::from_meta_with_cache(store, meta, Some(cache.clone()))
                .unwrap();
        // 24 KiB blocks: above the 16 KiB device floor of the test config.
        let mut blocks: Vec<Range<u64>> = (0..40u64)
            .map(|i| i * 40_000..i * 40_000 + 24 * 1024)
            .collect();
        // A few blocks at a time, each batch flushed before the next: more
        // than the submit queue at once would be dropped, not written.
        for (batch, chunk) in blocks.chunks(8).enumerate() {
            source
                .read_ranges_as(chunk, ReadGranularity::Block)
                .await
                .unwrap();
            // Wait for the device itself: a byte count of the payloads
            // undercounts what the device writes (each entry also carries
            // its key and header, rounded up to 4 KiB), so it let the next
            // batch in before this one was flushed, and a block was dropped.
            let RangeCacheBackend::Hybrid(hybrid) = &cache.cache else {
                panic!("a hybrid cache");
            };
            tokio::time::timeout(Duration::from_secs(20), hybrid.storage().wait())
                .await
                .unwrap_or_else(|_| panic!("batch {batch} never reached the device"));
        }
        cache.clear_memory();
        blocks.reverse();
        blocks.push(blocks[3].clone());
        let before = source.stats().remote_requests;
        let read = source.read_blocks_coalesced(&blocks).await.unwrap();
        for (range, bytes) in blocks.iter().zip(&read) {
            assert_eq!(bytes, &body.slice(range.start as usize..range.end as usize));
        }
        assert_eq!(
            source.stats().remote_requests,
            before,
            "every block from the device"
        );
        assert!(cache.stats().disk_hits >= 40);
        cache.close().await.unwrap();
    }

    #[tokio::test]
    async fn ranged_object_reads_are_counted_by_kind() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = ObjectPath::from("objects/counted");
        store
            .put(&location, PutPayload::from(Bytes::from(vec![1u8; 100_000])))
            .await
            .unwrap();
        let meta = store.head(&location).await.unwrap();
        let (requests, bytes) = object_store_read_totals(ObjectReadKind::Range);
        let source = PinnedObjectRangeSource::from_meta_with_cache(store, meta, None).unwrap();
        source.read_range(10..50_010).await.unwrap();
        let (after_requests, after_bytes) = object_store_read_totals(ObjectReadKind::Range);
        // Other tests read concurrently: at least this read is counted.
        assert!(after_requests > requests);
        assert!(after_bytes >= bytes + 50_000);
    }

    #[test]
    fn direct_io_mode_parses_its_spellings() {
        for (raw, mode) in [
            ("auto", DirectIoMode::Auto),
            (" AUTO ", DirectIoMode::Auto),
            ("on", DirectIoMode::On),
            ("1", DirectIoMode::On),
            ("true", DirectIoMode::On),
            ("off", DirectIoMode::Off),
            ("0", DirectIoMode::Off),
            ("False", DirectIoMode::Off),
        ] {
            assert_eq!(DirectIoMode::parse(raw), Some(mode), "{raw}");
        }
        assert_eq!(DirectIoMode::parse("direct"), None);
    }

    #[tokio::test]
    async fn hybrid_directory_is_process_exclusive() {
        let directory = tempfile::tempdir().unwrap();
        let config = hybrid_config(directory.path());
        let first = ImmutableRangeCache::open(config.clone()).await.unwrap();
        let error = ImmutableRangeCache::open(config).await.unwrap_err();
        assert!(matches!(error, RangeCacheError::DirectoryBusy { .. }));
        first.close().await.unwrap();
    }

    #[test]
    fn invalid_hybrid_limits_fail_before_foyer_allocates() {
        let directory = tempfile::tempdir().unwrap();
        let config = RangeCacheConfig::hybrid(2 * 1024 * 1024, directory.path(), 32 * 1024 * 1024);
        assert!(
            config.validate().is_err(),
            "persistent caches require an explicit store namespace"
        );

        let mut config = hybrid_config(directory.path());
        config.max_entry_bytes = config.block_size_bytes;
        let error = config.validate().unwrap_err();
        assert!(matches!(error, RangeCacheError::Configuration(_)));

        let mut config = hybrid_config(directory.path());
        config.page_size_bytes = 1;
        let error = config.validate().unwrap_err();
        assert!(matches!(error, RangeCacheError::Configuration(_)));

        let mut config = hybrid_config(directory.path());
        config.write_buffer_bytes += 1;
        let error = config.validate().unwrap_err();
        assert!(matches!(error, RangeCacheError::Configuration(_)));

        let mut config = hybrid_config(directory.path());
        config.write_buffer_bytes = config.ram_budget_bytes + 1;
        let error = config.validate().unwrap_err();
        assert!(matches!(error, RangeCacheError::Configuration(_)));

        let mut config = hybrid_config(directory.path());
        config.write_buffer_bytes = config.ram_budget_bytes / FOYER_WRITE_BUFFER_COUNT;
        let error = config.validate().unwrap_err();
        assert!(matches!(error, RangeCacheError::Configuration(_)));
    }
}

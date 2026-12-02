//! Device write errors under a running hybrid range cache.
//!
//! Its own test binary: `RLIMIT_FSIZE` is process-wide. With the limit set
//! below the block size, every device write past that offset of a block file
//! fails (`EFBIG`), the way a failing or read-only drive fails writes. The
//! cache must keep serving exact bytes (an entry whose write failed is a
//! miss, never other bytes), and no write error may reach a panic: the server
//! is built with `panic = "abort"`, so one would end the process.

#![cfg(target_os = "linux")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use namidb_storage::range_cache::{ImmutableRangeCache, RangeCacheConfig};

static PANICS: AtomicUsize = AtomicUsize::new(0);
/// Device write failures Foyer reported (its error events), so the test
/// cannot pass because no write ever failed.
static WRITE_ERRORS: AtomicUsize = AtomicUsize::new(0);

struct CountWriteErrors;

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CountWriteErrors {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let meta = event.metadata();
        if *meta.level() == tracing::Level::ERROR && meta.target().contains("flusher") {
            WRITE_ERRORS.fetch_add(1, Ordering::SeqCst);
        }
    }
}

const ENTRY: usize = 16 * 1024;
const BLOCK: usize = 1024 * 1024;

fn value(index: usize) -> Bytes {
    Bytes::from(
        (0..ENTRY)
            .map(|i| ((i * 13 + index * 7 + i / 512) % 251) as u8)
            .collect::<Vec<_>>(),
    )
}

fn key(index: usize) -> (String, std::ops::Range<u64>) {
    let start = (index % 32 * ENTRY) as u64;
    (
        format!("objects/werr-{:06}", index / 32),
        start..start + ENTRY as u64,
    )
}

fn set_file_size_limit(bytes: libc::rlim_t) {
    // SAFETY: plain libc calls on process state; SIGXFSZ ignored so a write
    // past the limit fails with EFBIG instead of killing the process.
    unsafe {
        libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        assert_eq!(libc::getrlimit(libc::RLIMIT_FSIZE, &mut limit), 0);
        limit.rlim_cur = bytes;
        assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE, &limit), 0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn device_write_errors_never_panic_and_never_serve_other_bytes() {
    use tracing_subscriber::layer::SubscriberExt;
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(CountWriteErrors))
        .unwrap();
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        PANICS.fetch_add(1, Ordering::SeqCst);
        default_hook(info);
    }));

    let dir = tempfile::Builder::new()
        .prefix(".range-cache-write-errors-")
        .tempdir_in(env!("CARGO_MANIFEST_DIR"))
        .unwrap();
    let mut config = RangeCacheConfig::hybrid(4 * 1024 * 1024, dir.path(), 32 * BLOCK);
    config.max_entry_bytes = 64 * 1024;
    config.page_size_bytes = ENTRY;
    config.device_min_entry_bytes = ENTRY;
    config.block_size_bytes = BLOCK;
    config.write_buffer_bytes = 256 * 1024;
    config.key_namespace = "test-write-errors".into();
    let cache = ImmutableRangeCache::open(config).await.unwrap();

    // Writes into the second half of every block file fail from here on.
    set_file_size_limit((BLOCK / 2) as libc::rlim_t);
    let mut served = 0usize;
    for round in 0..3 {
        for index in 0..3000 {
            let (path, range) = key(index);
            let _ = cache.insert_disk_only(&path, "g1", range, value(index));
            if index % 16 == 15 {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        }
        cache.clear_memory();
        for index in (0..3000).step_by(7) {
            let (path, range) = key(index);
            if let Some(bytes) = cache.get(&path, "g1", range).await.unwrap_or(None) {
                assert_eq!(
                    bytes,
                    value(index),
                    "round {round}: entry {index} served other bytes"
                );
                served += 1;
            }
        }
        assert_eq!(
            PANICS.load(Ordering::SeqCst),
            0,
            "round {round}: a write error panicked"
        );
    }
    let partial_errors = WRITE_ERRORS.load(Ordering::SeqCst);
    assert!(
        partial_errors > 0,
        "no device write failed: the fault was not injected"
    );
    // A device whose writes all fail.
    set_file_size_limit(0);
    for index in 3000..6000 {
        let (path, range) = key(index);
        let _ = cache.insert_disk_only(&path, "g1", range, value(index));
        if index % 16 == 15 {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    set_file_size_limit(libc::RLIM_INFINITY);
    assert_eq!(
        PANICS.load(Ordering::SeqCst),
        0,
        "a failing device panicked"
    );
    assert!(
        WRITE_ERRORS.load(Ordering::SeqCst) > partial_errors,
        "the failing device reported no write error"
    );
    assert!(
        served > 0,
        "the half of each block that can be written serves"
    );
    tokio::time::timeout(Duration::from_secs(60), cache.close())
        .await
        .expect("close does not hang after write errors")
        .unwrap();
}

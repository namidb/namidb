//! 3.6 c-write (FMW-4 / SRV-6): a concurrent-write fork charges its staged
//! rows and its read set to the statement's memory account as they grow,
//! stops early (and is sent to the writer) when they do not fit, and its
//! read set is counted in the process-wide gauge only while it lives.
//! One test per binary: the process-wide gauges are shared.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::cancel::{with_memory_hook, MemoryHook};
use namidb_storage::{ForkOutcome, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

/// Records persistent holds; refuses them past `limit`.
struct Account {
    held: AtomicUsize,
    limit: usize,
}

impl MemoryHook for Account {
    fn retain(&self, _bytes: usize) -> bool {
        true
    }
    fn probe(&self) -> bool {
        true
    }
    fn hold(&self, bytes: usize) -> bool {
        let next = self.held.load(Ordering::SeqCst) + bytes;
        if next > self.limit {
            return false;
        }
        self.held.store(next, Ordering::SeqCst);
        true
    }
}

fn record(i: usize) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([
            ("k".into(), Value::Str(format!("k{i}"))),
            ("pad".into(), Value::Str("p".repeat(500))),
        ]),
        schema_version: 1,
        ..Default::default()
    }
}

#[tokio::test]
async fn fork_staging_and_read_sets_are_charged_and_bounded() {
    if !namidb_storage::concurrent::fork_memory_accounting() {
        return;
    }
    let paths = NamespacePaths::new("tenants", NamespaceId::new("c-write-fork-mem").unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    writer
        .upsert_node("Doc", NodeId::new(), &record(0))
        .unwrap();
    writer.commit_batch().await.unwrap();

    // Within the account: the holds track the staged bytes and the reads.
    let account = Arc::new(Account {
        held: AtomicUsize::new(0),
        limit: usize::MAX,
    });
    let gauge_before = namidb_storage::concurrent::memory_stats().read_keys;
    let mut fork = writer.fork_for_concurrent_write().unwrap();
    let hook: Arc<dyn MemoryHook> = account.clone();
    let fork = with_memory_hook(Some(hook), async move {
        for i in 0..400 {
            fork.upsert_node("Doc", NodeId::new(), &record(i)).unwrap();
        }
        for i in 0..5_000 {
            fork.note_concurrent_property("Doc", "k", &Value::I64(i));
        }
        fork
    })
    .await;
    let held = account.held.load(Ordering::SeqCst);
    // 400 rows of > 500 bytes (charged in 64 KiB chunks) and 5 000 keys
    // of 16 bytes (charged 1 024 at a time).
    assert!(
        held >= 400 * 500 - 64 * 1024 + 4 * 1024 * 16 - 8 * 1024,
        "held {held}"
    );
    let reading = namidb_storage::concurrent::memory_stats().read_keys;
    // Counted 1 024 keys at a time.
    assert!(
        reading >= gauge_before + 4_096,
        "{gauge_before} -> {reading}"
    );
    let ForkOutcome::Ready(set) = fork.into_concurrent_write_set().unwrap() else {
        panic!("the fork is describable");
    };
    assert!(set.held_bytes() > 0 && set.held_bytes() <= set.bytes());
    drop(set);
    assert_eq!(
        namidb_storage::concurrent::memory_stats().read_keys,
        gauge_before,
        "a dropped write set returns its read keys"
    );

    // Past the account: the fork stops early, and says why.
    let small = Arc::new(Account {
        held: AtomicUsize::new(0),
        limit: 100 * 1024,
    });
    let stops = namidb_storage::concurrent::memory_stats().budget_stops;
    let mut fork = writer.fork_for_concurrent_write().unwrap();
    let hook: Arc<dyn MemoryHook> = small.clone();
    let (fork, staged_before_stop) = with_memory_hook(Some(hook), async move {
        let mut staged = 0usize;
        for i in 0..10_000 {
            if fork.upsert_node("Doc", NodeId::new(), &record(i)).is_err() {
                break;
            }
            staged += 1;
        }
        (fork, staged)
    })
    .await;
    assert!(
        staged_before_stop < 400,
        "stopped near 100 KiB, not after {staged_before_stop} rows"
    );
    let reason = fork
        .concurrent_unsupported()
        .expect("marked for the writer");
    assert!(reason.starts_with("budget"), "{reason}");
    assert!(namidb_storage::concurrent::memory_stats().budget_stops > stops);
    assert!(matches!(
        fork.into_concurrent_write_set().unwrap(),
        ForkOutcome::Unsupported(_)
    ));
    assert_eq!(
        namidb_storage::concurrent::memory_stats().read_keys,
        gauge_before
    );
}

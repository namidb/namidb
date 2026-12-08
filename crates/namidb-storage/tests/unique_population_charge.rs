//! 3.7 o-uniq: a unique check that must populate its map with a label scan
//! charges the keys it keeps to the statement's memory budget while it
//! scans. A label too large for the budget stops the statement with a
//! memory error instead of growing the process past its limit; with room,
//! the answers are the same as before.
//!
//! Single-purpose binary: point seeds are switched off before the first
//! check reads the switches, so every check here populates by a scan.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::cancel::{with_memory_hook, MemoryHook};
use namidb_storage::{NamespacePaths, NodeWriteRecord, UniqueProbe, WriterSession};
use object_store::memory::InMemory;

/// Refuses transient charges past `limit`; counts the peak.
struct Budget {
    held: AtomicUsize,
    peak: AtomicUsize,
    limit: usize,
}

impl MemoryHook for Budget {
    fn retain(&self, bytes: usize) -> bool {
        let next = self.held.fetch_add(bytes, Ordering::SeqCst) + bytes;
        self.peak.fetch_max(next, Ordering::SeqCst);
        next <= self.limit
    }
    fn release(&self, bytes: usize) {
        self.held.fetch_sub(bytes, Ordering::SeqCst);
    }
    fn probe(&self) -> bool {
        true
    }
}

fn record(code: i64) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([
            ("code".to_string(), Value::Str(format!("code-{code:08}"))),
            ("pad".to_string(), Value::Str("x".repeat(64))),
        ]),
        schema_version: 1,
        ..Default::default()
    }
}

#[tokio::test]
async fn a_population_scan_is_charged_to_the_statement_budget() {
    std::env::set_var("NAMIDB_UNIQUE_PROBE_POINT_SEED", "0");
    std::env::set_var("NAMIDB_UNIQUE_POINT_SEED_ANY_TYPE", "0");
    let paths = NamespacePaths::new("tenants", NamespaceId::new("o-uniq-charge").unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let mut held = NodeId::new();
    for code in 0..20_000i64 {
        let id = NodeId::new();
        if code == 777 {
            held = id;
        }
        writer.upsert_node("Acct", id, &record(code)).unwrap();
    }
    writer.commit_batch().await.unwrap();

    // Far less than 20,000 keys: the scan stops with a memory error.
    let small = Arc::new(Budget {
        held: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        limit: 256 * 1024,
    });
    let value = Value::Str("code-00000777".into());
    let hook: Arc<dyn MemoryHook> = small.clone();
    let refused = with_memory_hook(
        Some(hook),
        writer.unique_probe("Acct", &[("code", &value)], None),
    )
    .await;
    if namidb_storage::unique_scan_projection_enabled() {
        let error = refused.expect_err("a scan past the budget must stop");
        assert!(
            matches!(error, namidb_storage::Error::MemoryLimit),
            "{error:?}"
        );
        assert_eq!(
            small.held.load(Ordering::SeqCst),
            0,
            "the charge is released"
        );
    } else {
        // 3.6: the scan is not charged and loads the label anyway.
        assert_eq!(refused.unwrap(), UniqueProbe::Conflict(held));
        return;
    }

    // With room it answers exactly, and releases its charge afterwards.
    let large = Arc::new(Budget {
        held: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        limit: 256 * 1024 * 1024,
    });
    let hook: Arc<dyn MemoryHook> = large.clone();
    let got = with_memory_hook(Some(hook), async {
        let hit = writer
            .unique_probe("Acct", &[("code", &value)], None)
            .await
            .unwrap();
        let miss = writer
            .unique_probe(
                "Acct",
                &[("code", &Value::Str("code-99999999".into()))],
                None,
            )
            .await
            .unwrap();
        (hit, miss)
    })
    .await;
    assert_eq!(got, (UniqueProbe::Conflict(held), UniqueProbe::NoConflict));
    assert!(
        large.peak.load(Ordering::SeqCst) >= 20_000 * 16,
        "the kept keys were charged: peak {}",
        large.peak.load(Ordering::SeqCst)
    );
    assert_eq!(
        large.held.load(Ordering::SeqCst),
        0,
        "the charge is released"
    );
}

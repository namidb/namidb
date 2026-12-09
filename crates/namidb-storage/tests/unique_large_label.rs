//! 3.7 o-uniq: a unique check on a large label never loads the label.
//!
//! A writer whose staged batch holds more rows than a point seed used to walk
//! (other requests' rows awaiting their group commit), or a batch that took
//! more point seeds than its cap, populated the whole `(label, key)` map with
//! one label scan: every node of the label in memory plus one map entry per
//! node. On a label of millions of nodes that killed the process. Here the
//! same checks are answered by point seeds over the equality sidecars, the
//! memtable claimants and a unique map that tracks the staged rows, with the
//! exact answers a scan gives, through staged shadowing (deletes, re-keys,
//! relabels), rollback, commit, flush and a reopen that replays the WAL.
//!
//! Single-purpose binary: it sets `NAMIDB_UNIQUE_SCAN_MAX_ROWS` before the
//! first check reads it.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::value::Value;
use namidb_storage::{NamespacePaths, NodeWriteRecord, UniqueProbe, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

/// Every test of this binary holds this for its whole body: the unique-index
/// resets of `clear_shared_caches` (one test runs them on a loop) reach every
/// writer in the process, and the staged-row scan counter another test asserts
/// counts the walks those resets cause.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Labels above this many rows are "large" for this binary.
const SCAN_MAX_ROWS: &str = "200";

fn limit_scans() {
    // A value set outside (for example `0`, no limit) is kept, so the
    // switch can be checked against this test.
    if std::env::var_os("NAMIDB_UNIQUE_SCAN_MAX_ROWS").is_none() {
        std::env::set_var("NAMIDB_UNIQUE_SCAN_MAX_ROWS", SCAN_MAX_ROWS);
    }
}

fn record(code: Value) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([
            ("code".to_string(), code),
            ("pad".to_string(), Value::Str("x".repeat(16))),
        ]),
        schema_version: 1,
        ..Default::default()
    }
}

fn schema() -> namidb_core::Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Acct".into(),
            properties: vec![PropertyDef::new("code", DataType::Int64, false)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .build()
}

/// The strict answer from a scan of the read-your-own-writes overlay.
async fn expected(writer: &WriterSession, value: &Value, exclude: Option<NodeId>) -> UniqueProbe {
    let rows = writer.overlay_snapshot().scan_label("Acct").await.unwrap();
    let holders: Vec<NodeId> = rows
        .iter()
        .filter(|row| Some(row.id) != exclude)
        .filter(|row| {
            row.properties.get("code").is_some_and(|stored| {
                std::mem::discriminant(stored) == std::mem::discriminant(value) && stored == value
            })
        })
        .map(|row| row.id)
        .collect();
    match holders.as_slice() {
        [] => UniqueProbe::NoConflict,
        [one] => UniqueProbe::Conflict(*one),
        _ => panic!("duplicate holders of {value:?}: {holders:?}"),
    }
}

async fn check_all(writer: &WriterSession, codes: &[i64], context: &str) {
    for &code in codes {
        let value = Value::I64(code);
        let got = writer
            .unique_probe("Acct", &[("code", &value)], None)
            .await
            .unwrap();
        assert_eq!(
            got,
            expected(writer, &value, None).await,
            "{context}: code {code}"
        );
    }
}

fn probed_codes() -> Vec<i64> {
    let mut codes: Vec<i64> = (0..120).collect();
    codes.extend(2000..2010);
    codes.extend(5000..5030);
    codes.extend([9001, 9002, 7777, 123_456]);
    codes
}

#[tokio::test]
async fn a_busy_writer_answers_unique_checks_on_a_large_label_without_a_scan() {
    let _serial = SERIAL.lock().await;
    limit_scans();
    if !namidb_storage::unique_point_seed_any_type_enabled()
        || !namidb_storage::unique_point_seed_enabled()
    {
        return;
    }
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("o-uniq-large").unwrap());
    let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    let mut ids = BTreeMap::new();
    for code in 0..1000i64 {
        let id = NodeId::new();
        writer
            .upsert_node("Acct", id, &record(Value::I64(code)))
            .unwrap();
        ids.insert(code, id);
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    // Committed, not flushed: the memtable claimants answer these.
    for code in 2000..2050i64 {
        let id = NodeId::new();
        writer
            .upsert_node("Acct", id, &record(Value::I64(code)))
            .unwrap();
        ids.insert(code, id);
    }
    writer.commit_batch().await.unwrap();
    drop(writer);
    namidb_storage::prune_shared_caches(&paths);

    let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    assert!(
        writer.overlay_snapshot().label_rows_upper_bound("Acct") >= 1050,
        "the manifest bounds the label from above"
    );
    // Other requests' rows awaiting their group commit, staged before any
    // unique map exists: more than a point seed's staged-overlay walk took.
    for code in 5000..5600i64 {
        let id = NodeId::new();
        writer
            .upsert_node("Acct", id, &record(Value::I64(code)))
            .unwrap();
        ids.insert(code, id);
    }
    // Staged shadows of committed holders: a delete, a re-key, a relabel.
    writer.tombstone_node("Acct", ids[&8]).unwrap();
    writer
        .upsert_node("Acct", ids[&9], &record(Value::I64(9001)))
        .unwrap();
    writer
        .upsert_node("Other", ids[&10], &record(Value::I64(10)))
        .unwrap();
    writer
        .upsert_node("Acct", ids[&2001], &record(Value::I64(9002)))
        .unwrap();
    let codes = probed_codes();
    check_all(&writer, &codes, "staged batch").await;
    assert_eq!(
        writer.unique_index().populate_scans(),
        0,
        "no unique check scanned the label"
    );
    // Self-exclusion is exact too.
    assert_eq!(
        writer
            .unique_probe("Acct", &[("code", &Value::I64(9001))], Some(ids[&9]))
            .await
            .unwrap(),
        UniqueProbe::NoConflict
    );

    // Rows staged after the map exists are filed by the staging chokepoints.
    let fresh = NodeId::new();
    writer
        .upsert_node("Acct", fresh, &record(Value::I64(7777)))
        .unwrap();
    writer.tombstone_node("Acct", ids[&5001]).unwrap();
    writer
        .upsert_node("Acct", ids[&5002], &record(Value::I64(123_456)))
        .unwrap();
    // A key freed and claimed again inside the batch.
    let again = NodeId::new();
    writer
        .upsert_node("Acct", again, &record(Value::I64(8)))
        .unwrap();
    check_all(&writer, &codes, "after later staged rows").await;

    // Rollback restores the committed answers.
    writer.discard_batch();
    check_all(&writer, &codes, "after rollback").await;
    assert_eq!(writer.unique_index().populate_scans(), 0);

    // Stage again, commit, flush: still exact, still no scan.
    for code in 5000..5600i64 {
        writer
            .upsert_node("Acct", NodeId::new(), &record(Value::I64(code)))
            .unwrap();
    }
    writer.tombstone_node("Acct", ids[&8]).unwrap();
    writer
        .upsert_node("Acct", ids[&9], &record(Value::I64(9001)))
        .unwrap();
    check_all(&writer, &codes, "second batch").await;
    writer.commit_batch().await.unwrap();
    check_all(&writer, &codes, "committed").await;
    writer.flush(schema()).await.unwrap();
    check_all(&writer, &codes, "flushed").await;
    // A committed, unflushed batch, then a crash: the reopened writer replays
    // the WAL and answers the same.
    writer
        .upsert_node("Acct", NodeId::new(), &record(Value::I64(424_242)))
        .unwrap();
    writer.tombstone_node("Acct", ids[&11]).unwrap();
    writer.commit_batch().await.unwrap();
    assert_eq!(writer.unique_index().populate_scans(), 0);
    drop(writer);
    namidb_storage::prune_shared_caches(&paths);
    let writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    let mut codes = codes;
    codes.extend([11, 424_242]);
    check_all(&writer, &codes, "reopened").await;
    assert_eq!(writer.unique_index().populate_scans(), 0);
}

/// Batch priming a busy writer: more staged rows than the prime's cap.
#[tokio::test]
async fn a_batch_prime_on_a_busy_writer_seeds_every_key() {
    let _serial = SERIAL.lock().await;
    limit_scans();
    if !namidb_storage::unique_point_seed_any_type_enabled()
        || !namidb_storage::unique_point_seed_enabled()
    {
        return;
    }
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("o-uniq-prime").unwrap());
    let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    for code in 0..1000i64 {
        writer
            .upsert_node("Acct", NodeId::new(), &record(Value::I64(code)))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    // 5,000 staged rows: past `max(4 x tuples, 4096)`.
    for code in 10_000..15_000i64 {
        writer
            .upsert_node("Acct", NodeId::new(), &record(Value::I64(code)))
            .unwrap();
    }
    let tuples: Vec<Vec<Value>> = (900..1100i64)
        .chain(14_900..15_100)
        .map(|code| vec![Value::I64(code)])
        .collect();
    writer
        .prime_unique_keys("Acct", &["code".to_string()], &tuples)
        .await
        .unwrap();
    let walked = writer.staged_unique_overlay_rows_scanned();
    for tuple in &tuples {
        let got = writer
            .unique_probe("Acct", &[("code", &tuple[0])], None)
            .await
            .unwrap();
        assert_eq!(got, expected(&writer, &tuple[0], None).await, "{tuple:?}");
    }
    assert_eq!(writer.unique_index().populate_scans(), 0);
    // No per-row check walked the staged rows again.
    assert_eq!(writer.staged_unique_overlay_rows_scanned(), walked);
    let (tracking_maps, _) = namidb_storage::unique_staged_tracking_stats();
    assert!(tracking_maps >= 1);
}

/// Memory-pressure passes reset the unique index on their own thread, also
/// while a check is between its point seed and the probe that reads it. The
/// reset waits for the check, which never falls back to a label scan, and
/// the answers stay exact.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn memory_pressure_resets_never_turn_a_unique_check_into_a_label_scan() {
    let _serial = SERIAL.lock().await;
    limit_scans();
    if !namidb_storage::unique_point_seed_any_type_enabled()
        || !namidb_storage::unique_point_seed_enabled()
    {
        return;
    }
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("o-uniq-reset").unwrap());
    let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    for code in 0..1000i64 {
        writer
            .upsert_node("Acct", NodeId::new(), &record(Value::I64(code)))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    for code in 5000..5700i64 {
        writer
            .upsert_node("Acct", NodeId::new(), &record(Value::I64(code)))
            .unwrap();
    }
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let resets = {
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            let mut passes = 0u64;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                namidb_storage::clear_shared_caches();
                passes += 1;
                // The watchdog passes at most every 500 ms; this is far
                // denser.
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            passes
        })
    };
    let deferred_before = namidb_storage::unique_deferred_resets();
    for round in 0..3 {
        for code in (0..1000i64)
            .step_by(7)
            .chain((5000..5700).step_by(11))
            .chain(9000..9040)
        {
            let value = Value::I64(code);
            let got = writer
                .unique_probe("Acct", &[("code", &value)], None)
                .await
                .unwrap();
            assert_eq!(
                got,
                expected(&writer, &value, None).await,
                "round {round} code {code}"
            );
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let passes = resets.join().unwrap();
    eprintln!(
        "{passes} reset passes, {} deferred to the end of a check",
        namidb_storage::unique_deferred_resets() - deferred_before
    );
    assert!(passes > 0);
    assert_eq!(
        writer.unique_index().populate_scans(),
        0,
        "a reset between a seed and its probe never scans the label"
    );
}

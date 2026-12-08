//! 3.7: the scan gate charges a permit only for a scan that can hold a
//! large working set. A plan scanning a label the statistics catalog counts
//! below `NAMIDB_SCAN_GATE_MIN_ROWS` nodes is admitted at once while large
//! scans hold every permit; a large scan, or a scan of a label the catalog
//! cannot size, still waits for one.
//!
//! Single-test binary: the gates are process-wide and configured from the
//! environment on first use.

use std::time::Duration;

use namidb_query::{execute_write, parse, plan, Params, StatsCatalog};
use namidb_storage::WriterSession;

fn plan_for(text: &str, catalog: &StatsCatalog) -> namidb_query::LogicalPlan {
    plan(&parse(text).unwrap(), catalog).unwrap()
}

fn plain_plan(text: &str) -> namidb_query::LogicalPlan {
    plan_for(text, &StatsCatalog::empty())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn small_label_scans_pass_while_large_scans_hold_every_permit() {
    // Before anything touches the gates.
    std::env::set_var("NAMIDB_MAX_CONCURRENT_SCANS", "4");
    std::env::set_var("NAMIDB_SCAN_GATE_MIN_ROWS", "500");
    std::env::set_var("NAMIDB_MAX_CONCURRENT_QUERIES", "64");

    let (store, paths) = namidb_storage::parse_uri("memory://scan-gate-sized").unwrap();
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    for text in [
        "UNWIND range(1, 1000) AS i CREATE (:Big {i: i, name: 'b' + toString(i)})",
        "UNWIND range(1, 10) AS i CREATE (:Small {i: i, name: 's' + toString(i)})",
    ] {
        let write = plain_plan(text);
        execute_write(&write, &mut writer, &Params::new())
            .await
            .unwrap();
    }
    let schema = writer.snapshot().manifest().manifest.schema.clone();
    writer.flush(schema).await.unwrap();
    let catalog = StatsCatalog::from_manifest(&writer.snapshot().manifest().manifest);
    assert!(catalog.label("Big").unwrap().node_count >= 1000);
    assert!(catalog.label("Small").unwrap().node_count < 500);

    let big = plan_for(
        "MATCH (n:Big) WHERE n.name STARTS WITH 'b1' RETURN n.i AS i",
        &catalog,
    );
    let small = plan_for(
        "MATCH (n:Small) WHERE n.name STARTS WITH 's1' RETURN n.i AS i",
        &catalog,
    );
    // A small scan feeding an expansion into the large label: the largest
    // scanned label decides, so this still takes a permit.
    let both = plan_for(
        "MATCH (s:Small), (b:Big) WHERE s.i = b.i RETURN count(*) AS c",
        &catalog,
    );
    let unknown = plan_for(
        "MATCH (n:Unflushed) WHERE n.name = 'x' RETURN n.i AS i",
        &catalog,
    );
    let soon = || tokio::time::Instant::now() + Duration::from_secs(30);
    let admit = |plan: &namidb_query::LogicalPlan| {
        let plan = plan.clone();
        let catalog = catalog.clone();
        async move {
            namidb_server::acquire_read_admission_for_statement(
                &plan,
                None,
                None,
                None,
                soon(),
                Some(&catalog),
            )
            .await
            .unwrap()
        }
    };

    // Four large scans take every permit.
    let mut held = Vec::new();
    for _ in 0..4 {
        let admission = admit(&big).await;
        assert!(admission.holds_scan_permit());
        held.push(admission);
    }

    // A small scan is admitted at once, without a permit.
    let admission = tokio::time::timeout(Duration::from_secs(2), admit(&small))
        .await
        .expect("a small-label scan waited behind large scans");
    assert!(!admission.holds_scan_permit());
    drop(admission);

    // A large scan, a plan whose largest label is large, and a scan the
    // catalog cannot size all wait for a permit.
    for waiting in [&big, &both, &unknown] {
        assert!(
            tokio::time::timeout(Duration::from_millis(200), admit(waiting))
                .await
                .is_err(),
            "a large or unsized scan was admitted with every permit taken: {waiting:?}"
        );
    }
    // Without a catalog every scan is charged, as before 3.7.
    let uncatalogued = tokio::time::timeout(
        Duration::from_millis(200),
        namidb_server::acquire_read_admission_for_statement(&small, None, None, None, soon(), None),
    )
    .await;
    assert!(
        uncatalogued.is_err(),
        "a scan without a catalog passed free"
    );

    // A permit freed up: the waiting large scan gets it.
    held.pop();
    let admission = tokio::time::timeout(Duration::from_secs(2), admit(&big))
        .await
        .expect("a large scan never got the freed permit");
    assert!(admission.holds_scan_permit());
}

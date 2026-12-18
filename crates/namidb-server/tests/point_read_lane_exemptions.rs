//! A bounded point read is never refused early and never takes a permit of
//! the long-read class: whether a read may take the point-read lane is
//! asked only when one of those decisions is at stake, and the answer must
//! be the same as when every read asked it up front. Single-test binary
//! (the gates are process-wide OnceLocks configured from env).

use std::time::{Duration, Instant};

use namidb_server::short_reads::statement_key;

/// A point read: a lookup by id and one hop.
const POINT: &str = "MATCH (n) WHERE id(n) = 'missing' MATCH (n)-[:R]->(m) RETURN m.v AS v";
/// Not a point read (a variable-length expansion) and not a label scan, so
/// it takes no scan permit.
const VAR: &str = "MATCH (n) WHERE id(n) = 'missing' MATCH (n)-[:R*1..2]->(m) RETURN m.v AS v";

fn plan(query: &str) -> namidb_query::LogicalPlan {
    let q = namidb_query::parse(query).unwrap();
    namidb_query::plan(&q, &namidb_query::StatsCatalog::empty()).unwrap()
}

async fn admit(
    plan: &namidb_query::LogicalPlan,
    key: Option<u64>,
    window: Duration,
) -> Result<namidb_server::ReadAdmission, &'static str> {
    namidb_server::acquire_read_admission_for_statement(
        plan,
        key,
        None,
        None,
        tokio::time::Instant::now() + window,
        None,
    )
    .await
    .map_err(namidb_server::AdmissionRefused::knob)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn point_reads_skip_the_early_refusal_and_the_long_read_class() {
    std::env::set_var("NAMIDB_MAX_CONCURRENT_QUERIES", "2");
    std::env::set_var("NAMIDB_POINT_READ_SLOTS", "1");
    std::env::set_var("NAMIDB_LONG_READ_SLOTS", "1");
    std::env::set_var("NAMIDB_LONG_READ_MS", "20");
    std::env::set_var("NAMIDB_READ_QUEUE_MAX", "1");
    // Load shedding on: the long-read class refuses at the end of the
    // window (off, the default, a read that waited out its window for the
    // class goes on to the read slots without it, as 3.7 had no class).
    std::env::set_var("NAMIDB_ADMISSION_EARLY_REFUSE", "1");
    // The short-read lane off: only the point-read lane exempts a read.
    std::env::set_var("NAMIDB_SHORT_READ_SLOTS", "0");

    let (point, var) = (plan(POINT), plan(VAR));
    let (point_key, var_key) = (statement_key(POINT), statement_key(VAR));
    let window = Duration::from_millis(150);
    let quick = Duration::from_millis(100);

    // Both statements held their slot longer than the long-read threshold.
    for (plan, key) in [(&var, var_key), (&point, point_key)] {
        let held = admit(plan, Some(key), Duration::from_secs(2))
            .await
            .expect("an idle server admits");
        tokio::time::sleep(Duration::from_millis(60)).await;
        drop(held);
    }

    // The long class's only permit is taken (and one of the two read slots).
    let long = admit(&var, Some(var_key), Duration::from_secs(2))
        .await
        .expect("the long permit is free");

    // Another long read waits for the long permit and is refused.
    let refused = admit(&var, Some(var_key), window).await;
    assert_eq!(refused.err(), Some("NAMIDB_LONG_READ_SLOTS"));

    // A long point read does not take a long permit: admitted at once.
    let started = Instant::now();
    let laned = admit(&point, Some(point_key), window)
        .await
        .expect("a point read skips the long-read class");
    assert!(started.elapsed() < quick, "{:?}", started.elapsed());
    drop(laned);

    // Both read slots taken and one read queued: with a queue bound of one,
    // the next read is refused at once (queue_full) ...
    let other = admit(&var, None, Duration::from_secs(2))
        .await
        .expect("the second read slot is free");
    let queued = tokio::spawn({
        let var = var.clone();
        async move { admit(&var, None, Duration::from_secs(5)).await.map(drop) }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let started = Instant::now();
    assert_eq!(
        admit(&var, None, window).await.err(),
        Some("queue_full"),
        "a read that would queue past the bound is refused early"
    );
    assert!(started.elapsed() < quick, "{:?}", started.elapsed());

    // ... but a point read is not refused: it takes the point-read lane.
    let on_lane = namidb_server::statement::point_reads_on_lane();
    let started = Instant::now();
    let laned = admit(&point, None, window)
        .await
        .expect("a point read is never refused early");
    assert!(started.elapsed() < quick, "{:?}", started.elapsed());
    assert_eq!(namidb_server::statement::point_reads_on_lane(), on_lane + 1);
    drop(laned);

    drop(long);
    drop(other);
    queued.await.unwrap().expect("the queued read gets a slot");
}

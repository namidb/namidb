//! Regression: memory was
//! checked before the slot wait and never again, so a read that queued for
//! a slot was admitted even when memory ran out while it waited. Now the
//! read checks again once it has the slot; on failure it gives every
//! permit back and waits for memory, slot-less, within the same deadline.
//! Single-test binary (process-wide gates).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

static RESIDENT: AtomicUsize = AtomicUsize::new(1 << 20);

fn sampler() -> Option<usize> {
    Some(RESIDENT.load(Ordering::SeqCst))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queued_read_is_rechecked_after_slot() {
    // Load shedding on: a read still over the live-memory bound at its
    // deadline is refused (off, the default, it is admitted as in 3.7).
    std::env::set_var("NAMIDB_ADMISSION_EARLY_REFUSE", "1");
    let plan = {
        let q = namidb_query::parse("MATCH (n:X) RETURN count(n) AS n").unwrap();
        namidb_query::plan(&q, &namidb_query::StatsCatalog::empty()).unwrap()
    };
    let soon = || tokio::time::Instant::now() + Duration::from_millis(200);
    let mut failures = Vec::new();

    // Case 1: process ceiling reached while the read waits for a slot.
    {
        RESIDENT.store(1 << 20, Ordering::SeqCst);
        let gov = Arc::new(
            namidb_server::memory::MemoryGovernor::new(1 << 30)
                .with_resident_sampler(sampler)
                .with_admission_wait(Duration::from_secs(5)),
        );
        let ns = Arc::new(tokio::sync::Semaphore::new(1));
        let held = namidb_server::acquire_read_admission_until(&plan, Some(&ns), soon())
            .await
            .expect("first admission");
        let waiter = tokio::spawn({
            let plan = plan.clone();
            let ns = Arc::clone(&ns);
            let gov = Arc::clone(&gov);
            async move {
                namidb_server::acquire_read_admission_with_memory(
                    &plan,
                    Some(&ns),
                    Some(&gov),
                    tokio::time::Instant::now() + Duration::from_millis(800),
                )
                .await
                .map(drop)
            }
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        // While it waits for the slot, the process goes over its ceiling.
        RESIDENT.store(2 << 30, Ordering::SeqCst);
        drop(held);
        let result = waiter.await.unwrap();
        println!("case1 (ceiling crossed while queued): {result:?}");
        if !matches!(result, Err(namidb_server::AdmissionRefused::Memory(_))) {
            failures.push(format!("case1: admitted over the ceiling: {result:?}"));
        }
        // Control: the same read arriving now is refused for memory.
        let fresh = namidb_server::acquire_read_admission_with_memory(
            &plan,
            Some(&ns),
            Some(&gov),
            tokio::time::Instant::now() + Duration::from_millis(100),
        )
        .await
        .map(drop);
        println!("case1 control (arrives over the ceiling): {fresh:?}");
        assert_eq!(
            ns.available_permits(),
            1,
            "the refused read gave its slot back"
        );
        RESIDENT.store(1 << 20, Ordering::SeqCst);
    }

    // Case 1b: memory comes back before the deadline: the read that gave
    // its slot back is admitted, and while it waited for memory the slot
    // was free for others.
    {
        RESIDENT.store(1 << 20, Ordering::SeqCst);
        let gov = Arc::new(
            namidb_server::memory::MemoryGovernor::new(1 << 30)
                .with_resident_sampler(sampler)
                .with_admission_wait(Duration::from_secs(5)),
        );
        let ns = Arc::new(tokio::sync::Semaphore::new(1));
        let held = namidb_server::acquire_read_admission_until(&plan, Some(&ns), soon())
            .await
            .expect("first admission");
        let waiter = tokio::spawn({
            let plan = plan.clone();
            let ns = Arc::clone(&ns);
            let gov = Arc::clone(&gov);
            async move {
                namidb_server::acquire_read_admission_with_memory(
                    &plan,
                    Some(&ns),
                    Some(&gov),
                    tokio::time::Instant::now() + Duration::from_millis(2_000),
                )
                .await
                .map(drop)
            }
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        RESIDENT.store(2 << 30, Ordering::SeqCst);
        drop(held);
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(
            !waiter.is_finished(),
            "waits for memory within its deadline"
        );
        assert_eq!(
            ns.available_permits(),
            1,
            "a read waiting for memory holds no slot"
        );
        RESIDENT.store(1 << 20, Ordering::SeqCst);
        let result = waiter.await.unwrap();
        println!("case1b (memory came back): {result:?}");
        if result.is_err() {
            failures.push(format!(
                "case1b: refused although memory came back: {result:?}"
            ));
        }
        assert_eq!(ns.available_permits(), 1);
    }

    // Case 2: query pool fills while the read waits for a slot.
    {
        let gov = Arc::new(
            namidb_server::memory::MemoryGovernor::new(1 << 30)
                .with_resident_sampler(sampler)
                .with_admission_wait(Duration::from_secs(5)),
        );
        let pool = Arc::clone(gov.query_memory_pool().expect("pool"));
        let ns = Arc::new(tokio::sync::Semaphore::new(1));
        let held = namidb_server::acquire_read_admission_until(&plan, Some(&ns), soon())
            .await
            .expect("first admission");
        let waiter = tokio::spawn({
            let plan = plan.clone();
            let ns = Arc::clone(&ns);
            let gov = Arc::clone(&gov);
            async move {
                namidb_server::acquire_read_admission_with_memory(
                    &plan,
                    Some(&ns),
                    Some(&gov),
                    tokio::time::Instant::now() + Duration::from_millis(800),
                )
                .await
                .map(drop)
            }
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        // Another statement (e.g. unpulled Bolt rows) fills the pool.
        let hog = namidb_query::QueryMemoryBudget::new(usize::MAX).with_pool(Arc::clone(&pool));
        hog.charge(pool.capacity_bytes()).expect("fill pool");
        assert!(!gov.query_pool_has_room());
        drop(held);
        let result = waiter.await.unwrap();
        println!("case2 (pool filled while queued): {result:?}");
        if !matches!(result, Err(namidb_server::AdmissionRefused::Memory(_))) {
            failures.push(format!("case2: admitted into a full pool: {result:?}"));
        }
        drop(hog);
        assert_eq!(ns.available_permits(), 1);
    }

    // Case 3: live memory crosses its bound while the read waits for a
    // slot, with another read running: refused for live memory at its
    // deadline, its slot given back. A lone read still runs.
    {
        let ns = Arc::new(tokio::sync::Semaphore::new(1));
        let other_gate = Arc::new(tokio::sync::Semaphore::new(1));
        let running = namidb_server::acquire_read_admission_until(&plan, Some(&other_gate), soon())
            .await
            .expect("another read runs");
        let held = namidb_server::acquire_read_admission_until(&plan, Some(&ns), soon())
            .await
            .expect("first admission");
        let waiter = tokio::spawn({
            let plan = plan.clone();
            let ns = Arc::clone(&ns);
            async move {
                namidb_server::acquire_read_admission_with_memory(
                    &plan,
                    Some(&ns),
                    None,
                    tokio::time::Instant::now() + Duration::from_millis(800),
                )
                .await
                .map(drop)
            }
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        namidb_server::set_live_over_for_tests(true);
        drop(held);
        let result = waiter.await.unwrap();
        println!("case3 (live bound crossed while queued): {result:?}");
        match &result {
            Err(namidb_server::AdmissionRefused::Queue(knob)) if *knob == "live_memory" => {}
            other => failures.push(format!("case3: admitted over the live bound: {other:?}")),
        }
        assert_eq!(
            ns.available_permits(),
            1,
            "the refused read gave its slot back"
        );
        // The only read left: it runs although live memory is over.
        drop(running);
        let lone = namidb_server::acquire_read_admission_with_memory(
            &plan,
            Some(&ns),
            None,
            tokio::time::Instant::now() + Duration::from_millis(200),
        )
        .await
        .map(drop);
        namidb_server::set_live_over_for_tests(false);
        if lone.is_err() {
            failures.push(format!("case3: a lone read was refused: {lone:?}"));
        }
    }

    assert!(failures.is_empty(), "{failures:#?}");
}

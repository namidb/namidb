//! rQ78-1 (3.8 Q8): a top-k whose keys read a late-bound node ranks a
//! materialised input, where the 3.7 routes keep a bounded heap.
//!
//! - When that input passed the memory budget, the fallback to the 3.7
//!   routes ran on a budget whose refusal is sticky, so it stopped too: the
//!   statement failed where 3.7 answered. The fallback now starts from the
//!   budget as it was before the try (a process-pressure stop stands).
//! - The input may hold only `late_bind::materialise_bound` rows: a larger
//!   one goes to the 3.7 routes after at most that many rows, instead of
//!   being held whole up to the statement's row cap.
//!   An input a grouping or DISTINCT holds whole anyway (no 3.7 route
//!   streams it) is not bounded.
//! - The batched list route's serial fallback after a memory stop had the
//!   same sticky refusal.
//!
//! Every query is compared with late binding (or the batched route) off,
//! which is the 3.7 plan.

#![allow(clippy::await_holding_lock)]

use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::NamespaceId;
use namidb_core::schema::{EdgeTypeDef, LabelDef, Schema, SchemaBuilder};
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::late_bind::{late_bind_counts, set_for_tests};
use namidb_query::{
    execute, execute_with_limits, execute_write, lower, optimize, parse, with_query_memory,
    LogicalPlan, Params, QueryMemoryBudget, Row,
};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

struct Late;
impl Late {
    fn set(on: bool) -> Self {
        set_for_tests(Some(on));
        Late
    }
}
impl Drop for Late {
    fn drop(&mut self) {
        set_for_tests(None);
    }
}

struct Batched;
impl Batched {
    fn set(on: bool) -> Self {
        namidb_query::exec::batched_list::set_for_tests(Some(on));
        Batched
    }
}
impl Drop for Batched {
    fn drop(&mut self) {
        namidb_query::exec::batched_list::set_for_tests(None);
    }
}

fn schema(labels: &[&str], edges: &[(&str, &str, &str)]) -> Schema {
    let mut b = SchemaBuilder::new();
    for name in labels {
        b = b
            .label(LabelDef {
                name: (*name).into(),
                properties: vec![],
            })
            .unwrap();
    }
    for (name, s, d) in edges {
        b = b
            .edge_type(EdgeTypeDef {
                name: (*name).into(),
                src_label: (*s).into(),
                dst_label: (*d).into(),
                properties: vec![],
            })
            .unwrap();
    }
    b.build()
}

async fn write(w: &mut WriterSession, text: &str) {
    let plan = lower(&parse(text).unwrap()).unwrap();
    execute_write(&plan, w, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    w.commit_batch().await.unwrap();
}

async fn open(name: &str) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name.to_string()).unwrap());
    WriterSession::open(store, paths).await.unwrap()
}

fn plan_of(w: &WriterSession, q: &str) -> LogicalPlan {
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    optimize(lower(&parse(q).unwrap()).unwrap(), &catalog)
}

fn text(rows: &[Row]) -> Vec<String> {
    rows.iter().map(|r| format!("{:?}", r.bindings)).collect()
}

/// 300 persons with a 200-byte bio, 3 000 K edges (about 30 000 two-hop
/// rows), flushed.
async fn people(name: &str) -> WriterSession {
    let mut w = open(name).await;
    write(
        &mut w,
        &format!(
            "UNWIND range(0, 299) AS i CREATE (:P {{mid: i, name: 'p' + toString(i % 17), \
             bio: '{}' + toString(i)}})",
            "b".repeat(200)
        ),
    )
    .await;
    write(
        &mut w,
        "MATCH (a:P), (b:P) WHERE (a.mid * 7 + b.mid * 3) % 30 = 0 CREATE (a)-[:K]->(b)",
    )
    .await;
    w.flush(schema(&["P"], &[("K", "P", "P")])).await.unwrap();
    w
}

const TOPK: &str = "MATCH (a:P)-[:K]->(b:P)-[:K]->(c:P) WHERE a <> c \
                    RETURN c.name AS n, b.mid AS m ORDER BY m DESC, n LIMIT 3";

/// The reviewer's reproduction: at every budget where the 3.7 plan answers,
/// the late plan answers the same.
#[tokio::test(flavor = "current_thread")]
async fn a_late_topk_answers_wherever_the_37_plan_answers() {
    let _s = serial();
    let w = people("rq78-mem").await;
    let snap = w.snapshot();
    let mut regressions = Vec::new();
    let mut answered = 0;
    for kib in [256usize, 512, 1024, 2048, 4096, 8192, 16384, 32768] {
        let run = |on: bool| {
            let plan = plan_of(&w, TOPK);
            let snap = &snap;
            async move {
                let _l = Late::set(on);
                let budget = Arc::new(QueryMemoryBudget::new(kib * 1024));
                with_query_memory(Some(budget), execute(&plan, snap, &Params::new()))
                    .await
                    .map(|rows| text(&rows))
                    .map_err(|e| e.to_string())
            }
        };
        let off = run(false).await;
        let on = run(true).await;
        println!(
            "budget {kib} KiB: off ok={} on={:?}",
            off.is_ok(),
            on.as_ref().err()
        );
        if off.is_ok() {
            answered += 1;
            if on != off {
                regressions.push(kib);
            }
        }
    }
    assert!(answered >= 2, "the sweep never let the 3.7 plan answer");
    assert!(
        regressions.is_empty(),
        "late binding fails where 3.7 answers, at budgets (KiB) {regressions:?}"
    );
}

/// An input past the materialise bound goes to the 3.7 routes (and answers
/// as they do) without a row cap or a budget to stop it; a small one stays
/// late.
#[tokio::test(flavor = "current_thread")]
async fn a_large_late_topk_input_takes_the_37_route() {
    let _s = serial();
    let w = people("rq78-bound").await;
    let snap = w.snapshot();
    let answer = |q: &'static str, on: bool| {
        let plan = plan_of(&w, q);
        let snap = &snap;
        async move {
            let _l = Late::set(on);
            execute_with_limits(&plan, snap, &Params::new(), None, None)
                .await
                .map(|rows| text(&rows))
                .map_err(|e| e.to_string())
        }
    };
    let off = answer(TOPK, false).await;
    let c0 = late_bind_counts();
    let on = answer(TOPK, true).await;
    let c1 = late_bind_counts();
    assert!(off.is_ok(), "{off:?}");
    assert_eq!(on, off);
    assert!(
        c1.fallbacks > c0.fallbacks,
        "a two-hop input of ~30 000 rows was materialised whole"
    );

    const SMALL: &str = "MATCH (a:P)-[:K]->(b:P)-[:K]->(c:P) WHERE a.mid < 3 AND a <> c \
                         RETURN c.name AS n, b.mid AS m ORDER BY m DESC, n LIMIT 3";
    let off = answer(SMALL, false).await;
    let c0 = late_bind_counts();
    let on = answer(SMALL, true).await;
    let c1 = late_bind_counts();
    assert_eq!(on, off);
    assert_eq!(
        c1.fallbacks, c0.fallbacks,
        "a small input left the late route"
    );
    assert!(
        c1.hydrations > c0.hydrations,
        "the late route did not serve"
    );
}

/// A top-k over a grouping (`ORDER BY count DESC LIMIT k`, LDBC ic5) ranks
/// rows the grouping holds whole in every route: no 3.7 route streams it
/// into a bounded heap. So the materialise bound does not apply there; it
/// used to stop the grouping's own input (about 24 000 rows here, past
/// 16 384) and send the statement through its fallback, which did the work
/// twice.
#[tokio::test(flavor = "current_thread")]
async fn a_late_topk_over_a_grouping_is_not_bounded() {
    let _s = serial();
    let mut w = open("rq78-grouped").await;
    write(
        &mut w,
        "UNWIND range(0, 29999) AS i \
         CREATE (:P {mid: i})-[:K]->(:Q {mid: i, name: 'q' + toString(i % 97)})",
    )
    .await;
    write(
        &mut w,
        "MATCH (q:Q) WHERE q.mid % 5 = 0 CREATE (:P {mid: -1 - q.mid})-[:K]->(q)",
    )
    .await;
    w.flush(schema(&["P", "Q"], &[("K", "P", "Q")]))
        .await
        .unwrap();
    let snap = w.snapshot();
    let answer = |q: &'static str, on: bool| {
        let plan = plan_of(&w, q);
        let snap = &snap;
        async move {
            let _l = Late::set(on);
            execute_with_limits(&plan, snap, &Params::new(), None, None)
                .await
                .map(|rows| text(&rows))
                .map_err(|e| e.to_string())
        }
    };
    // (A plain `count(p)` is answered by a path count, with no grouped
    // Expand to bind `q` late.)
    for q in [
        "MATCH (p:P)-[:K]->(q:Q) WHERE p.mid % 3 <> 1 WITH q, count(p) AS c \
         RETURN q.name AS n, c ORDER BY c DESC, q.mid LIMIT 3",
        "MATCH (p:P)-[:K]->(q:Q) WITH q, sum(p.mid) AS c WHERE c > 100 \
         RETURN q.name AS n, c ORDER BY q.mid DESC LIMIT 5",
    ] {
        let off = answer(q, false).await;
        let c0 = late_bind_counts();
        let on = answer(q, true).await;
        let c1 = late_bind_counts();
        assert!(off.is_ok(), "{q}: {off:?}");
        assert_eq!(on, off, "{q}");
        assert!(
            c1.hydrations > c0.hydrations,
            "{q}: the late route did not serve"
        );
        assert_eq!(
            c1.fallbacks, c0.fallbacks,
            "{q}: a grouped input was bounded and fell back (the work done twice)"
        );
    }
}

/// The batched list route hands a window that stops on memory to the serial
/// loop; that loop must not inherit the stop.
#[tokio::test(flavor = "current_thread")]
async fn a_batched_list_window_stopped_on_memory_is_answered_serially() {
    let _s = serial();
    let w = people("rq78-batched").await;
    let snap = w.snapshot();
    const Q: &str = "MATCH (f:P) WHERE f.mid < 120 OPTIONAL MATCH (f)-[:K]->(m:P) \
                     WITH f, collect(m) AS ms \
                     RETURN f.mid AS f, size([x IN ms WHERE (x)-[:K]->(:P)-[:K]->(f)]) AS n \
                     ORDER BY f";
    let mut regressions = Vec::new();
    let mut answered = 0;
    let (_, _, fb0) = namidb_query::exec::batched_list::counters();
    for kib in [64usize, 128, 192, 256, 384, 512, 768, 1024, 2048, 8192] {
        let run = |on: bool| {
            let plan = plan_of(&w, Q);
            let snap = &snap;
            async move {
                let _b = Batched::set(on);
                let budget = Arc::new(QueryMemoryBudget::new(kib * 1024));
                with_query_memory(Some(budget), execute(&plan, snap, &Params::new()))
                    .await
                    .map(|rows| text(&rows))
                    .map_err(|e| e.to_string())
            }
        };
        let off = run(false).await;
        let on = run(true).await;
        println!(
            "budget {kib} KiB: off ok={} on={:?}",
            off.is_ok(),
            on.as_ref().err()
        );
        if off.is_ok() {
            answered += 1;
            if on != off {
                regressions.push(kib);
            }
        }
    }
    let (_, _, fb1) = namidb_query::exec::batched_list::counters();
    println!("windows handed back: {}", fb1 - fb0);
    assert!(answered >= 2, "the sweep never let the serial loop answer");
    assert!(
        regressions.is_empty(),
        "the batched route fails where the serial loop answers, at budgets (KiB) {regressions:?}"
    );
}

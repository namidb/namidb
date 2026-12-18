//! 3.8: unit tests of the admission decisions, with stubbed inputs.

use super::*;

fn env_of(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    move |name| {
        pairs
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.to_string())
    }
}

/// The early refusals are opt-in; these tests exercise them.
fn settings_for(base: usize) -> Settings {
    Settings::resolve(8, base, false, env_of(&[(EARLY_REFUSE_ENV, "1")]))
}

#[test]
fn defaults_follow_the_cpus_and_an_explicit_slot_count_turns_adaptation_off() {
    let s = Settings::resolve(32, 64, false, env_of(&[]));
    assert!(s.adaptive);
    // Opt-in: with them on by default 3.8.0 candidates refused reads that
    // 3.7.0 waited for and answered.
    assert!(!s.early_refuse);
    assert!(Settings::resolve(32, 64, false, env_of(&[(EARLY_REFUSE_ENV, "1")])).early_refuse);
    assert_eq!(s.max_slots, 512);
    assert_eq!(s.long_slots, 0, "no long-read class by default, as in 3.7");
    let shedding = Settings::resolve(32, 64, false, env_of(&[(EARLY_REFUSE_ENV, "1")]));
    assert_eq!(
        shedding.long_slots, 32,
        "with load shedding: one per CPU, half the slots"
    );
    assert_eq!(s.queue_max, 0, "no fixed queue bound by default");
    // No cold bound by default (a burst from idle is
    // served within the window, as in 3.7).
    assert_eq!(s.cold_queue_max, 0);
    assert_eq!(s.long_read, Duration::from_millis(DEFAULT_LONG_READ_MS));
    assert_eq!(s.live_memory_percent, DEFAULT_LIVE_MEMORY_PERCENT);

    // A 2-CPU engine with load shedding: 4 slots, 2 of them for long
    // statements, up to 32.
    let small = Settings::resolve(2, 4, false, env_of(&[(EARLY_REFUSE_ENV, "1")]));
    assert_eq!((small.max_slots, small.long_slots), (32, 2));
    assert_eq!(small.cold_queue_max, 0);
    let bounded = Settings::resolve(2, 4, false, env_of(&[(COLD_QUEUE_MAX_ENV, "64")]));
    assert_eq!(bounded.cold_queue_max, 64);

    // The operator set NAMIDB_MAX_CONCURRENT_QUERIES: it is the limit.
    let explicit = Settings::resolve(32, 128, true, env_of(&[]));
    assert!(!explicit.adaptive);
    assert_eq!(explicit.long_slots, 0);
    // ... unless the switches say otherwise.
    let forced = Settings::resolve(
        32,
        128,
        true,
        env_of(&[(ADAPTIVE_ENV, "1"), (LONG_SLOTS_ENV, "40")]),
    );
    assert!(forced.adaptive);
    assert_eq!(forced.long_slots, 40);

    // One slot: no long class (it would leave nothing to short reads).
    let one = Settings::resolve(4, 1, true, env_of(&[(LONG_SLOTS_ENV, "3")]));
    assert_eq!(one.long_slots, 0);
    // No gate: nothing adapts.
    assert!(!Settings::resolve(4, 0, false, env_of(&[])).adaptive);

    let off = Settings::resolve(
        8,
        16,
        false,
        env_of(&[
            (EARLY_REFUSE_ENV, "0"),
            (QUEUE_MAX_ENV, "40"),
            (LIVE_MEMORY_PERCENT_ENV, "0"),
            (ADAPTIVE_MAX_ENV, "8"),
        ]),
    );
    assert!(!off.early_refuse);
    assert_eq!(off.queue_max, 40);
    assert_eq!(off.live_memory_percent, 0);
    assert_eq!(off.max_slots, 16, "never below the base");
}

fn warm(rate: f64) -> DrainView {
    DrainView {
        samples: 1_000,
        buckets: 10,
        rate: Some(rate),
    }
}

#[test]
fn a_fixed_queue_bound_refuses_the_excess_at_once() {
    // One slot taken, NAMIDB_READ_QUEUE_MAX=4, nine more arrivals: four wait,
    // five are refused (the design's unit case).
    let mut s = settings_for(1);
    s.queue_max = 4;
    let cold = DrainView {
        samples: 0,
        buckets: 0,
        rate: None,
    };
    let refused = (1..=9)
        .filter(|position| decide_early(*position, Duration::from_secs(5), cold, &s).is_some())
        .count();
    assert_eq!(refused, 5);
    assert_eq!(
        decide_early(5, Duration::from_secs(5), cold, &s),
        Some(EarlyRefusal::QueueFull)
    );
    // The bound holds even with early refusal off.
    s.early_refuse = false;
    assert!(decide_early(5, Duration::from_secs(5), warm(1e6), &s).is_some());
}

#[test]
fn expected_wait_refuses_only_what_cannot_make_it_with_margin() {
    let s = settings_for(4);
    // 10 reads/s, 1 s left: place 11 expects 1.1 s (< 1.2 x 1 s) and waits;
    // place 13 expects 1.3 s and is refused.
    assert_eq!(
        decide_early(11, Duration::from_secs(1), warm(10.0), &s),
        None
    );
    assert_eq!(
        decide_early(13, Duration::from_secs(1), warm(10.0), &s),
        Some(EarlyRefusal::ExpectedWait)
    );
    // A fast-draining queue serves thousands (the warm 8,192-connection
    // run would have kept every request).
    assert_eq!(
        decide_early(8_000, Duration::from_secs(10), warm(65_000.0), &s),
        None
    );
    // Too few samples (cold, just restarted): no expected-wait refusal.
    let thin = DrainView {
        samples: MIN_DRAIN_SAMPLES - 1,
        buckets: 5,
        rate: Some(0.5),
    };
    assert_eq!(decide_early(40, Duration::from_millis(100), thin, &s), None);
    // ... or measured within a single second.
    let one_second = DrainView {
        samples: 500,
        buckets: 1,
        rate: Some(0.5),
    };
    assert_eq!(
        decide_early(40, Duration::from_millis(100), one_second, &s),
        None
    );
    // A slow gate (6 reads/s, one slot of 160 ms reads) refuses early once
    // it has the samples: 20 queued with 3 s left expect 3.5 s.
    let slow = DrainView {
        samples: MIN_DRAIN_SAMPLES,
        buckets: 4,
        rate: Some(6.0),
    };
    assert_eq!(
        decide_early(21, Duration::from_secs(3), slow, &s),
        None,
        "21 / 6 = 3.5 s < 1.2 x 3 s"
    );
    assert_eq!(
        decide_early(23, Duration::from_secs(3), slow, &s),
        Some(EarlyRefusal::ExpectedWait)
    );
    // ... no cold bound by default: a burst of any size from idle waits
    // out its window (the 3.7 rule) ...
    assert_eq!(decide_early(5_000, Duration::from_secs(9), thin, &s), None);
    // ... and an explicit NAMIDB_READ_QUEUE_COLD_MAX is the only bound.
    let mut cold = s.clone();
    cold.cold_queue_max = 64;
    assert_eq!(decide_early(64, Duration::from_secs(9), thin, &cold), None);
    assert_eq!(
        decide_early(65, Duration::from_secs(9), thin, &cold),
        Some(EarlyRefusal::ColdQueueFull)
    );
    assert_eq!(
        decide_early(65, Duration::from_secs(9), warm(1_000.0), &cold),
        None,
        "a warm meter: expected_wait decides"
    );
    // Switched off: the window decides, as in 3.7.
    let mut off = s.clone();
    off.early_refuse = false;
    assert_eq!(
        decide_early(1_000, Duration::from_millis(1), warm(1.0), &off),
        None
    );
}

const SEC: u64 = 1_000_000_000;

#[test]
fn the_drain_meter_measures_saturated_stretches_only() {
    let meter = DrainMeter::new();
    // Second 1: 101 completions over 0.5 s = 200/s while saturated.
    for i in 0..=100u64 {
        meter.note_at(SEC + i * 5_000_000);
    }
    // Still inside second 1: the filling second is left out.
    assert_eq!(meter.view_at(SEC + 900_000_000).samples, 0);
    let view = meter.view_at(2 * SEC + 1);
    assert_eq!(view.samples, 101);
    assert_eq!(view.buckets, 1);
    let rate = view.rate.unwrap();
    assert!((rate - 200.0).abs() < 1.0, "{rate}");
    // An idle stretch between saturated seconds does not dilute the rate.
    for i in 0..=50u64 {
        meter.note_at(6 * SEC + i * 10_000_000);
    }
    let view = meter.view_at(7 * SEC);
    assert_eq!(view.samples, 152);
    assert_eq!(view.buckets, 2);
    let rate = view.rate.unwrap();
    // (100 + 50) intervals over (0.5 + 0.5) s.
    assert!((rate - 150.0).abs() < 1.0, "{rate}");
    // Ten seconds later the window has moved past both.
    assert_eq!(meter.view_at(17 * SEC).samples, 0);
    assert_eq!(meter.view_at(17 * SEC).rate, None);
    // A bucket reused for a later second starts over.
    meter.note_at(21 * SEC);
    let view = meter.view_at(22 * SEC);
    assert_eq!(view.samples, 1);
    assert_eq!(view.rate, None, "one completion gives no rate");
}

fn inputs(cpu: f64, queued: bool, drain: f64, admitted: usize, extra: usize) -> ControlInputs {
    ControlInputs {
        cpu_busy: Some(cpu),
        queued,
        live_over: false,
        drain: Some(drain),
        admitted,
        base: 16,
        extra,
        max_slots: 64,
    }
}

#[test]
fn the_controller_grows_while_it_pays_and_backs_off_when_it_does_not() {
    let mut c = Controller::default();
    // Queue and idle CPUs (reads waiting on the store): grow by an eighth.
    assert_eq!(
        c.decide(inputs(0.2, true, 100.0, 16, 0)),
        ControlAction::Grow(2)
    );
    // Throughput rose with the slots: keep growing.
    assert_eq!(
        c.decide(inputs(0.25, true, 112.0, 18, 2)),
        ControlAction::Grow(2)
    );
    // More slots, same throughput, each read slower: step back, then hold.
    assert_eq!(
        c.decide(inputs(0.25, true, 112.0, 24, 4)),
        ControlAction::Shrink(2)
    );
    for _ in 0..FREEZE_TICKS - 1 {
        assert_eq!(
            c.decide(inputs(0.25, true, 112.0, 18, 2)),
            ControlAction::Hold
        );
    }
    // CPUs busy: no growth; saturated: shrink.
    assert_eq!(
        c.decide(inputs(0.7, true, 112.0, 18, 2)),
        ControlAction::Hold
    );
    assert_eq!(
        c.decide(inputs(0.9, true, 112.0, 18, 2)),
        ControlAction::Shrink(2)
    );
    // Never above the maximum.
    let mut c = Controller::default();
    assert_eq!(
        c.decide(inputs(0.1, true, 100.0, 63, 47)),
        ControlAction::Grow(1)
    );
    assert_eq!(
        c.decide(inputs(0.1, true, 100.0, 64, 48)),
        ControlAction::Hold
    );
}

#[test]
fn the_controller_gives_slots_back_on_memory_idleness_or_no_reading() {
    let mut c = Controller::default();
    let mut live = inputs(0.1, true, 100.0, 40, 24);
    live.live_over = true;
    assert_eq!(
        c.decide(live),
        ControlAction::Shrink(24),
        "all extra at once"
    );
    // No queue for IDLE_TICKS ticks: one step back.
    let mut c = Controller::default();
    for _ in 0..IDLE_TICKS - 1 {
        assert_eq!(c.decide(inputs(0.1, false, 5.0, 2, 8)), ControlAction::Hold);
    }
    assert_eq!(
        c.decide(inputs(0.1, false, 5.0, 2, 8)),
        ControlAction::Shrink(3)
    );
    // Without a CPU reading nothing adapts.
    let mut c = Controller::default();
    let mut blind = inputs(0.1, true, 100.0, 16, 0);
    blind.cpu_busy = None;
    assert_eq!(c.decide(blind), ControlAction::Hold);
    blind.extra = 4;
    assert_eq!(c.decide(blind), ControlAction::Shrink(4));
}

#[test]
fn live_memory_bound_and_hysteresis() {
    assert_eq!(live_limit_for(Some(1_000), 80), Some(800));
    assert_eq!(live_limit_for(Some(1_000), 0), None);
    assert_eq!(live_limit_for(None, 80), None);
    assert!(!next_live_over(false, 799, Some(800)));
    assert!(next_live_over(false, 800, Some(800)));
    // Stays over until below 90% of the bound.
    assert!(next_live_over(true, 730, Some(800)));
    assert!(!next_live_over(true, 700, Some(800)));
    assert!(!next_live_over(true, 10_000, None));
}

#[tokio::test(flavor = "current_thread")]
async fn a_resizable_gate_grows_at_once_and_shrinks_as_permits_come_back() {
    let sem: &'static Semaphore = Box::leak(Box::new(Semaphore::new(2)));
    let gate: &'static Resizable = Box::leak(Box::new(Resizable::new(sem)));
    gate.grow(3);
    assert_eq!((sem.available_permits(), gate.extra()), (5, 3));
    // Every permit held: a shrink is owed and paid as permits come back.
    let mut held: Vec<_> = (0..5).map(|_| sem.try_acquire().unwrap()).collect();
    gate.shrink(2);
    assert_eq!((gate.extra(), gate.debt()), (1, 2));
    tokio::task::yield_now().await;
    for _ in 0..5 {
        drop(held.pop());
        for _ in 0..4 {
            tokio::task::yield_now().await;
        }
    }
    assert_eq!(gate.debt(), 0);
    assert_eq!(sem.available_permits(), 3, "base 2 + extra 1");
    // Free permits are forgotten at once.
    gate.shrink(1);
    assert_eq!(
        (sem.available_permits(), gate.extra(), gate.debt()),
        (2, 0, 0)
    );
    // Shrinking below the base is impossible.
    gate.shrink(5);
    assert_eq!(sem.available_permits(), 2);
    // A grow cancels what is still owed before adding permits.
    gate.grow(3);
    let held: Vec<_> = (0..5).map(|_| sem.try_acquire().unwrap()).collect();
    gate.shrink(3);
    assert_eq!(gate.debt(), 3);
    gate.grow(1);
    assert_eq!((gate.extra(), gate.debt()), (1, 2));
    drop(held);
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
    assert_eq!(gate.debt(), 0);
    assert_eq!(sem.available_permits(), 3);
}

#[test]
fn hold_times_teach_the_long_class() {
    let key = 0x5157_0007_u64;
    assert!(!is_long(key), "unknown statements are not long");
    record_hold(key, settings().long_read * 4);
    assert!(is_long(key));
    // A run of short executions brings it back.
    for _ in 0..6 {
        record_hold(key, Duration::from_millis(1));
    }
    assert!(!is_long(key));
}

#[test]
fn a_wait_dropped_before_it_ended_counts_as_abandoned() {
    let before = abandoned_queued();
    let waiting = Waiting::enter(Queue::Scan);
    waiting.done();
    assert_eq!(abandoned_queued(), before);
    drop(Waiting::enter(Queue::Scan));
    assert!(abandoned_queued() > before);
}

#[test]
fn refusals_are_counted_by_gate_and_reason() {
    let count = |gate: &str, reason: &str| {
        refusals()
            .into_iter()
            .find(|(g, r, _)| *g == gate && *r == reason)
            .map(|(_, _, n)| n)
            .unwrap()
    };
    let before = count("read_slots", "expected_wait");
    count_refusal("read_slots", "expected_wait");
    count_refusal("no_such_gate", "x");
    assert_eq!(count("read_slots", "expected_wait"), before + 1);
}

#[test]
fn the_wait_histogram_buckets_by_upper_bound() {
    let (before, _) = wait_histogram();
    observe_wait(Duration::from_millis(3));
    observe_wait(Duration::from_secs(60));
    let (after, sum) = wait_histogram();
    assert_eq!(after[1], before[1] + 1, "3 ms is in the 5 ms bucket");
    assert_eq!(after[WAIT_BUCKETS.len()], before[WAIT_BUCKETS.len()] + 1);
    assert!(sum >= 60.0);
}

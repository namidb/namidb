//! 3.8: read admission that degrades gracefully.
//!
//! The read gate of [`crate::acquire_read_admission_for_statement`] used to
//! be a fixed number of slots (two per CPU) with a FIFO queue of unbounded
//! length in front of it: under a load the engine could not serve, every
//! request waited out the whole admission window and only then heard
//! `overloaded`, and reads that spend most of their time waiting on the
//! object store held their slots with the CPUs idle. This module holds what
//! changes that:
//!
//! - **Early refusal.** A read about to queue for a read slot is refused at
//!   once (`overloaded`, `details.reason`) when it cannot be admitted in
//!   time: `expected_wait` when its place in the queue divided by the rate
//!   reads have been leaving the gate while it was full ([`DrainMeter`])
//!   exceeds the time left in its admission window by more than
//!   [`EXPECTED_WAIT_MARGIN`]; `queue_full` when the queue already holds
//!   `NAMIDB_READ_QUEUE_MAX` reads (off by default: a bound by slot count
//!   would refuse a fast-draining queue that serves everyone), or, while
//!   the meter lacks [`MIN_DRAIN_SAMPLES`] saturated completions in its
//!   last 10 s (a just-started engine, or one whose gate was not saturated
//!   for 10 s), more than `NAMIDB_READ_QUEUE_COLD_MAX` (off by default:
//!   a burst from idle drains like any other, and 3.7 served it).
//! - **Adaptive read slots.** [`spawn_controller`] grows the gate while
//!   reads queue and the CPUs are idle (reads waiting on store I/O), keeps
//!   growth only while it raises the drain rate, and shrinks it when the
//!   CPUs are saturated, when the queue has been empty for a while, or when
//!   live memory is high.
//! - **A reserve for short reads.** A statement whose recent executions
//!   held their slot longer than `NAMIDB_LONG_READ_MS` takes a permit of the
//!   long-read class first; that class has fewer permits than the gate, so
//!   long statements cannot take every slot from short ones.
//! - **A bound on live memory.** When the process's resident memory outside
//!   the caches reaches `NAMIDB_READ_LIVE_MEMORY_PERCENT` of the memory it
//!   may use, new reads wait (and are refused at the end of their window
//!   with `memory_pressure`, `details.reason: live_memory`) while at least
//!   one read is running; extra adaptive slots are withdrawn at once.
//! - Counters behind the metrics: refusals by gate and reason, the
//!   admission wait histogram, queue depths, abandoned reads.
//!
//! Every decision is a pure function over a small input struct, tested
//! with stubbed inputs; the statics below only feed them.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use tokio::sync::Semaphore;

// ── settings ────────────────────────────────────────────────────────────

/// `1` turns read load shedding on: the early refusals (a read whose
/// expected wait, from the queue's measured drain rate, exceeds what is
/// left of its window is refused at once), and the refusals at the end of
/// the admission window of the gates 3.7 did not have or did not bound (the
/// scan gate, the long-read class, the live-memory bound). Default off: the
/// 3.7 behaviour (with the refusals on, 3.8.0 candidates refused reads that
/// 3.7.0 waited for and answered): a scan permit is waited for without a
/// bound of its own, and a read that waited out its window for a long-read
/// permit or for live memory is admitted as 3.7 would have admitted it.
pub const EARLY_REFUSE_ENV: &str = "NAMIDB_ADMISSION_EARLY_REFUSE";
/// Hard bound on reads queued for a read slot (`0`, the default: none).
pub const QUEUE_MAX_ENV: &str = "NAMIDB_READ_QUEUE_MAX";
/// Bound on the queue while the drain meter holds too few saturated
/// completions in its last 10 s to give a rate: right after start, and
/// again after any 10 s in which the gate was not saturated (`0`, the
/// default: none, the window decides as in 3.7). A
/// default of 16 x slots refused 75-85% of a burst from idle that 3.7.0
/// served within the window.
pub const COLD_QUEUE_MAX_ENV: &str = "NAMIDB_READ_QUEUE_COLD_MAX";
/// `1` / `0` forces adaptive read slots on / off. Default: on unless
/// `NAMIDB_MAX_CONCURRENT_QUERIES` is set.
pub const ADAPTIVE_ENV: &str = "NAMIDB_ADAPTIVE_READ_SLOTS";
/// Most read slots the adaptive gate may grow to.
pub const ADAPTIVE_MAX_ENV: &str = "NAMIDB_ADAPTIVE_READ_SLOTS_MAX";
/// Permits of the long-read class (`0`: no class). Default: none, as in
/// 3.7; with read load shedding on ([`EARLY_REFUSE_ENV`]) one per CPU,
/// below the read slots, unless `NAMIDB_MAX_CONCURRENT_QUERIES` is set.
pub const LONG_SLOTS_ENV: &str = "NAMIDB_LONG_READ_SLOTS";
/// Slot-hold time above which a statement counts as long.
pub const LONG_READ_MS_ENV: &str = "NAMIDB_LONG_READ_MS";
/// Live memory (what the memory guard measures, minus caches: 3.8 the
/// memory in use, before that the resident set), in percent of the memory the
/// process may use, at which new reads wait (`0`: no bound).
pub const LIVE_MEMORY_PERCENT_ENV: &str = "NAMIDB_READ_LIVE_MEMORY_PERCENT";

/// Default of [`LONG_READ_MS_ENV`].
pub const DEFAULT_LONG_READ_MS: u64 = 100;
/// Default of [`LIVE_MEMORY_PERCENT_ENV`].
pub const DEFAULT_LIVE_MEMORY_PERCENT: usize = 80;

/// Saturated completions the drain meter needs (over at least
/// [`MIN_RATE_BUCKETS`] seconds) before an `expected_wait` refusal may
/// happen. Not 64 as first designed: over a 10 s window that would keep a
/// gate draining under 6.4 reads/s (one slot and 150 ms reads, or a small
/// engine whose reads wait on a remote store) from ever refusing early,
/// which is exactly where the window-long waits hurt most (measured: 55
/// samples in 10 s with one slot).
pub const MIN_DRAIN_SAMPLES: u64 = 20;
/// Whole seconds with a measured drain span an `expected_wait` refusal
/// needs.
pub const MIN_RATE_BUCKETS: u32 = 2;
/// An `expected_wait` refusal needs the expected wait to exceed the time
/// left by this factor.
pub const EXPECTED_WAIT_MARGIN: f64 = 1.2;

/// The admission settings, resolved once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Settings {
    /// Read slots the gate starts with (and never shrinks below).
    pub base_slots: usize,
    pub early_refuse: bool,
    pub queue_max: usize,
    pub cold_queue_max: usize,
    pub adaptive: bool,
    pub max_slots: usize,
    /// Permits of the long-read class at the base size (0: no class).
    pub long_slots: usize,
    pub long_read: Duration,
    pub live_memory_percent: usize,
}

impl Settings {
    /// Resolve from the environment for `cpus` CPUs and a gate of
    /// `base_slots` (0: no gate), `explicit_slots` when the operator set
    /// `NAMIDB_MAX_CONCURRENT_QUERIES`.
    pub(crate) fn resolve(
        cpus: usize,
        base_slots: usize,
        explicit_slots: bool,
        env: impl Fn(&str) -> Option<String>,
    ) -> Self {
        let num = |name: &str| env(name).and_then(|raw| raw.trim().parse::<usize>().ok());
        let flag = |name: &str| {
            env(name).and_then(|raw| match raw.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "off" | "no" => Some(false),
                "1" | "true" | "on" | "yes" => Some(true),
                _ => None,
            })
        };
        let cpus = cpus.max(1);
        let adaptive = base_slots > 0 && flag(ADAPTIVE_ENV).unwrap_or(!explicit_slots);
        // 8 x the base, at least 32: on 2 CPUs with a 20 ms store, one-hop
        // reads at 64 connections ran 202 q/s capped at 16 slots and 560 q/s
        // at 64 slots with the CPUs still idle (a 3.8 load test).
        let max_slots = num(ADAPTIVE_MAX_ENV)
            .unwrap_or_else(|| base_slots.saturating_mul(8).max(32))
            .max(base_slots);
        let early_refuse = flag(EARLY_REFUSE_ENV).unwrap_or(false);
        // The class is part of read load shedding: off by default, as 3.7
        // had no class (on by default, a long statement queued behind the
        // class's permits for its whole window where 3.7.0 found a free
        // read slot and answered at once).
        let default_long = if explicit_slots || base_slots < 2 || !early_refuse {
            0
        } else {
            // One per CPU: CPU-bound long statements can still use every
            // CPU, and the other half of the two-per-CPU slots stays with
            // short ones. The verifier's three quarters of the CPUs cost
            // 25% of long throughput with a CPU idle (4 CPUs, 10% long
            // reads at 64 connections: 37 -> 27.6 long/s); one per CPU kept
            // 34.7 long/s and short p50 0.13 ms, p99 5.2 ms (the same load test).
            cpus.min(base_slots - 1)
        };
        let long_slots = match num(LONG_SLOTS_ENV) {
            Some(n) if base_slots >= 2 => n.min(base_slots - 1),
            Some(_) => 0,
            None => default_long,
        };
        Self {
            base_slots,
            early_refuse,
            queue_max: num(QUEUE_MAX_ENV).unwrap_or(0),
            cold_queue_max: num(COLD_QUEUE_MAX_ENV).unwrap_or(0),
            adaptive,
            max_slots,
            long_slots,
            long_read: Duration::from_millis(
                num(LONG_READ_MS_ENV)
                    .map(|n| n as u64)
                    .unwrap_or(DEFAULT_LONG_READ_MS),
            ),
            live_memory_percent: num(LIVE_MEMORY_PERCENT_ENV)
                .unwrap_or(DEFAULT_LIVE_MEMORY_PERCENT)
                .min(100),
        }
    }
}

/// The process's settings (the read gate's base size comes from
/// [`crate::read_gate_base`]).
pub(crate) fn settings() -> &'static Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    SETTINGS.get_or_init(|| {
        let (base, explicit) = crate::read_gate_base();
        Settings::resolve(crate::available_cpus(), base, explicit, |name| {
            std::env::var(name).ok()
        })
    })
}

// ── the drain meter ─────────────────────────────────────────────────────

const BUCKETS: usize = 10;

#[derive(Default)]
struct Bucket {
    /// Second index + 1 this bucket holds (0: never used).
    stamp: AtomicU64,
    count: AtomicU64,
    first_ns: AtomicU64,
    last_ns: AtomicU64,
}

/// Completions of reads that left the read gate while it was saturated
/// (every slot taken or reads queued), in ten one-second buckets. Within a
/// bucket the span from its first to its last saturated completion is the
/// time the gate was draining at capacity, so `completions / span` is the
/// gate's service rate, unbiased by idle stretches.
pub(crate) struct DrainMeter {
    origin: Instant,
    buckets: [Bucket; BUCKETS],
}

/// What the meter says now.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DrainView {
    /// Saturated completions in the last ten whole seconds.
    pub samples: u64,
    /// Seconds among those that gave a drain span.
    pub buckets: u32,
    /// Reads per second the gate drained at while saturated.
    pub rate: Option<f64>,
}

/// A bucket's span below this does not give a rate.
const MIN_BUCKET_SPAN_NS: u64 = 20_000_000;

impl DrainMeter {
    pub(crate) fn new() -> Self {
        Self {
            origin: Instant::now(),
            buckets: Default::default(),
        }
    }

    fn now_ns(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    pub(crate) fn note(&self) {
        self.note_at(self.now_ns());
    }

    pub(crate) fn note_at(&self, now_ns: u64) {
        let second = now_ns / 1_000_000_000;
        let bucket = &self.buckets[(second as usize) % BUCKETS];
        let stamp = second + 1;
        let current = bucket.stamp.load(Ordering::Acquire);
        if current != stamp
            && bucket
                .stamp
                .compare_exchange(current, stamp, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            bucket.count.store(0, Ordering::Relaxed);
            bucket.first_ns.store(u64::MAX, Ordering::Relaxed);
            bucket.last_ns.store(0, Ordering::Relaxed);
        }
        bucket.count.fetch_add(1, Ordering::Relaxed);
        bucket.first_ns.fetch_min(now_ns, Ordering::Relaxed);
        bucket.last_ns.fetch_max(now_ns, Ordering::Relaxed);
    }

    pub(crate) fn view(&self) -> DrainView {
        self.view_at(self.now_ns())
    }

    /// The last ten whole seconds before `now_ns` (the current second is
    /// still filling and is left out).
    pub(crate) fn view_at(&self, now_ns: u64) -> DrainView {
        let second = now_ns / 1_000_000_000;
        let mut samples = 0u64;
        let mut intervals = 0u64;
        let mut span_ns = 0u64;
        let mut buckets = 0u32;
        for bucket in &self.buckets {
            let stamp = bucket.stamp.load(Ordering::Acquire);
            // stamp = s + 1 for second s; keep s in [second - 10, second - 1].
            if stamp == 0 || stamp > second || stamp + (BUCKETS as u64) < second + 1 {
                continue;
            }
            let count = bucket.count.load(Ordering::Relaxed);
            samples += count;
            let first = bucket.first_ns.load(Ordering::Relaxed);
            let last = bucket.last_ns.load(Ordering::Relaxed);
            if count >= 2 && last > first && last - first >= MIN_BUCKET_SPAN_NS {
                intervals += count - 1;
                span_ns += last - first;
                buckets += 1;
            }
        }
        DrainView {
            samples,
            buckets,
            rate: (span_ns > 0).then(|| intervals as f64 / (span_ns as f64 / 1e9)),
        }
    }
}

fn meter() -> &'static DrainMeter {
    static METER: OnceLock<DrainMeter> = OnceLock::new();
    METER.get_or_init(DrainMeter::new)
}

/// Reads waiting for a slot of the read gate (not the lanes).
static GATE_WAITING: AtomicUsize = AtomicUsize::new(0);
/// Reads waiting for a long-read-class permit.
static LONG_WAITING: AtomicUsize = AtomicUsize::new(0);
/// Reads waiting for a scan permit.
static SCAN_WAITING: AtomicUsize = AtomicUsize::new(0);
/// Reads waiting for a read slot or a lane slot (point reads, short reads)
/// or for their namespace's gate.
static LANE_WAITING: AtomicUsize = AtomicUsize::new(0);
/// Set whenever the gate was seen saturated; the controller clears it.
static SATURATED_SEEN: AtomicBool = AtomicBool::new(false);

/// Which wait a [`Waiting`] guard counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Queue {
    ReadSlots,
    Long,
    Scan,
    Lane,
}

impl Queue {
    fn counter(self) -> &'static AtomicUsize {
        match self {
            Queue::ReadSlots => &GATE_WAITING,
            Queue::Long => &LONG_WAITING,
            Queue::Scan => &SCAN_WAITING,
            Queue::Lane => &LANE_WAITING,
        }
    }
}

/// Counts one read waiting in `queue` while held. Dropped before it was
/// [`Waiting::done`] (the client went away mid-wait), it counts the read as
/// abandoned in the queue.
pub(crate) struct Waiting {
    queue: Queue,
    done: bool,
}

impl Waiting {
    pub(crate) fn enter(queue: Queue) -> Self {
        queue.counter().fetch_add(1, Ordering::AcqRel);
        if queue == Queue::ReadSlots {
            SATURATED_SEEN.store(true, Ordering::Relaxed);
        }
        Self { queue, done: false }
    }

    /// The wait ended (admitted or refused), not abandoned.
    pub(crate) fn done(mut self) {
        self.done = true;
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.queue.counter().fetch_sub(1, Ordering::AcqRel);
        if !self.done {
            ABANDONED_QUEUED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Reads waiting in each queue: (read slots, long class, scan gate,
/// lanes and namespace gates).
pub fn queue_depths() -> (usize, usize, usize, usize) {
    (
        GATE_WAITING.load(Ordering::Relaxed),
        LONG_WAITING.load(Ordering::Relaxed),
        SCAN_WAITING.load(Ordering::Relaxed),
        LANE_WAITING.load(Ordering::Relaxed),
    )
}

/// A read released its admission: counted by the meter when the gate was
/// saturated at that moment.
pub(crate) fn note_drained() {
    let saturated = GATE_WAITING.load(Ordering::Relaxed) > 0
        || crate::read_gate_semaphore().is_some_and(|gate| gate.available_permits() == 0);
    if saturated {
        SATURATED_SEEN.store(true, Ordering::Relaxed);
        meter().note();
    }
}

/// The drain meter's current view.
pub fn drain_view() -> (u64, Option<f64>) {
    let view = meter().view();
    (view.samples, view.rate)
}

// ── early refusal ───────────────────────────────────────────────────────

/// Why a read was refused before it queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EarlyRefusal {
    /// `NAMIDB_READ_QUEUE_MAX` reads already queued.
    QueueFull,
    /// The meter gives no rate and `NAMIDB_READ_QUEUE_COLD_MAX` is reached.
    ColdQueueFull,
    /// Its turn would come after its admission window.
    ExpectedWait,
}

/// Decide whether a read whose place in the read-slot queue would be
/// `position` (1 = first) and that has `left` before its admission
/// deadline must be refused now.
pub(crate) fn decide_early(
    position: usize,
    left: Duration,
    view: DrainView,
    settings: &Settings,
) -> Option<EarlyRefusal> {
    if settings.queue_max > 0 && position > settings.queue_max {
        return Some(EarlyRefusal::QueueFull);
    }
    if !settings.early_refuse {
        return None;
    }
    if view.samples < MIN_DRAIN_SAMPLES || view.buckets < MIN_RATE_BUCKETS {
        return (settings.cold_queue_max > 0 && position > settings.cold_queue_max)
            .then_some(EarlyRefusal::ColdQueueFull);
    }
    let rate = view.rate.filter(|rate| *rate > 0.0)?;
    let expected = position as f64 / rate;
    (expected > left.as_secs_f64() * EXPECTED_WAIT_MARGIN).then_some(EarlyRefusal::ExpectedWait)
}

/// [`decide_early`] for a read that will have to wait for a read slot:
/// its place counts every read ahead of it on the way to a slot (waiting
/// for a slot, a scan permit or a long-class permit). `None` at once when
/// the gate has a free slot and nobody waits.
/// Whether read load shedding is on ([`EARLY_REFUSE_ENV`]).
pub(crate) fn sheds_load() -> bool {
    settings().early_refuse
}

pub(crate) fn early_refusal(deadline: tokio::time::Instant) -> Option<EarlyRefusal> {
    let waiting = GATE_WAITING.load(Ordering::Relaxed);
    let full = waiting > 0
        || crate::read_gate_semaphore().is_some_and(|gate| gate.available_permits() == 0);
    if !full {
        return None;
    }
    let position =
        waiting + SCAN_WAITING.load(Ordering::Relaxed) + LONG_WAITING.load(Ordering::Relaxed) + 1;
    let left = deadline.saturating_duration_since(tokio::time::Instant::now());
    decide_early(position, left, meter().view(), settings())
}

// ── the long-read class ─────────────────────────────────────────────────

/// What the server remembers of each statement's recent slot-hold times.
struct LongTable {
    held_ms: HashMap<u64, f64>,
}

const LONG_TABLE_MAX: usize = 4096;
/// Weight of the newest execution.
const LONG_EWMA_ALPHA: f64 = 0.5;

fn long_table() -> &'static Mutex<LongTable> {
    static TABLE: OnceLock<Mutex<LongTable>> = OnceLock::new();
    TABLE.get_or_init(|| {
        Mutex::new(LongTable {
            held_ms: HashMap::new(),
        })
    })
}

/// Whether the statement `key` recently held its slot for longer than the
/// long-read threshold.
pub(crate) fn is_long(key: u64) -> bool {
    let threshold = settings().long_read.as_secs_f64() * 1000.0;
    long_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .held_ms
        .get(&key)
        .is_some_and(|held| *held > threshold)
}

fn record_hold(key: u64, held: Duration) {
    let ms = held.as_secs_f64() * 1000.0;
    let mut table = long_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if table.held_ms.len() >= LONG_TABLE_MAX && !table.held_ms.contains_key(&key) {
        table.held_ms.clear();
    }
    let entry = table.held_ms.entry(key).or_insert(ms);
    *entry += LONG_EWMA_ALPHA * (ms - *entry);
}

/// Records how long a read held its admission, for [`is_long`].
pub(crate) struct HoldTicket {
    key: u64,
    admitted: Instant,
}

impl HoldTicket {
    pub(crate) fn new(key: u64) -> Self {
        Self {
            key,
            admitted: Instant::now(),
        }
    }
}

impl HoldTicket {
    /// The admission was given back unused: record nothing.
    pub(crate) fn disarm(self) {
        std::mem::forget(self);
    }
}

impl Drop for HoldTicket {
    fn drop(&mut self) {
        record_hold(self.key, self.admitted.elapsed());
    }
}

/// The long-read class gate, `None` when the class is off.
pub(crate) fn long_gate() -> Option<&'static Resizable> {
    static GATE: OnceLock<Option<Resizable>> = OnceLock::new();
    GATE.get_or_init(|| {
        let permits = settings().long_slots;
        (permits > 0).then(|| Resizable::new(Box::leak(Box::new(Semaphore::new(permits)))))
    })
    .as_ref()
}

// ── a semaphore that grows and shrinks ──────────────────────────────────

/// A gate whose size the controller changes: [`Resizable::grow`] adds
/// permits; [`Resizable::shrink`] forgets free ones and, for permits held
/// right now, takes them back as they are released (a reclaim task queues
/// for them, so the gate shrinks in FIFO order with the reads).
pub(crate) struct Resizable {
    sem: &'static Semaphore,
    extra: AtomicUsize,
    debt: AtomicUsize,
    reclaiming: AtomicBool,
}

impl Resizable {
    pub(crate) fn new(sem: &'static Semaphore) -> Self {
        Self {
            sem,
            extra: AtomicUsize::new(0),
            debt: AtomicUsize::new(0),
            reclaiming: AtomicBool::new(false),
        }
    }

    pub(crate) fn semaphore(&self) -> &'static Semaphore {
        self.sem
    }

    /// Permits added above the base size.
    pub(crate) fn extra(&self) -> usize {
        self.extra.load(Ordering::Acquire)
    }

    /// Permits still to be taken back.
    pub(crate) fn debt(&self) -> usize {
        self.debt.load(Ordering::Acquire)
    }

    pub(crate) fn grow(&self, n: usize) {
        if n == 0 {
            return;
        }
        // Cancel a pending shrink first.
        let cancelled = take_up_to(&self.debt, n);
        if n > cancelled {
            self.sem.add_permits(n - cancelled);
        }
        self.extra.fetch_add(n, Ordering::AcqRel);
    }

    pub(crate) fn shrink(&'static self, n: usize) {
        let taken = take_up_to(&self.extra, n);
        if taken == 0 {
            return;
        }
        let forgotten = self.sem.forget_permits(taken);
        let owed = taken - forgotten;
        if owed > 0 {
            self.debt.fetch_add(owed, Ordering::AcqRel);
            self.spawn_reclaim();
        }
    }

    fn spawn_reclaim(&'static self) {
        if self.reclaiming.swap(true, Ordering::AcqRel) {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            self.reclaiming.store(false, Ordering::Release);
            return;
        };
        handle.spawn(async move {
            loop {
                if self.debt.load(Ordering::Acquire) == 0 {
                    break;
                }
                let Ok(permit) = self.sem.acquire().await else {
                    break;
                };
                let paid = take_up_to(&self.debt, 1) == 1;
                if paid {
                    permit.forget();
                } else {
                    break;
                }
            }
            self.reclaiming.store(false, Ordering::Release);
            // A shrink that raced the exit above starts a new task.
            if self.debt.load(Ordering::Acquire) > 0 {
                self.spawn_reclaim();
            }
        });
    }
}

/// Subtract up to `n` from `counter` (never below zero); returns what was
/// subtracted.
fn take_up_to(counter: &AtomicUsize, n: usize) -> usize {
    let mut current = counter.load(Ordering::Acquire);
    loop {
        let taken = current.min(n);
        if taken == 0 {
            return 0;
        }
        match counter.compare_exchange_weak(
            current,
            current - taken,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return taken,
            Err(actual) => current = actual,
        }
    }
}

/// The read gate as a [`Resizable`], `None` without a gate.
pub(crate) fn read_gate() -> Option<&'static Resizable> {
    static GATE: OnceLock<Option<Resizable>> = OnceLock::new();
    GATE.get_or_init(|| crate::read_gate_semaphore().map(Resizable::new))
        .as_ref()
}

// ── live memory ─────────────────────────────────────────────────────────

/// Whether live memory is at or above its bound (set by the controller).
static LIVE_OVER: AtomicBool = AtomicBool::new(false);
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE_LIMIT: AtomicUsize = AtomicUsize::new(0);
static LIVE_WAITS: AtomicU64 = AtomicU64::new(0);

/// The live-memory bound in bytes for a process that may use
/// `available` bytes (`None`: unknown, no bound).
pub(crate) fn live_limit_for(available: Option<usize>, percent: usize) -> Option<usize> {
    let available = available.filter(|bytes| *bytes > 0)?;
    (percent > 0).then(|| available / 100 * percent)
}

/// Next value of the "over" flag: set at the bound, cleared below 90% of
/// it (hysteresis, so admissions do not flap).
pub(crate) fn next_live_over(over: bool, live: usize, limit: Option<usize>) -> bool {
    match limit {
        None => false,
        Some(limit) if over => live >= limit / 10 * 9,
        Some(limit) => live >= limit,
    }
}

/// (live bytes, bound, over) as last sampled.
pub fn live_memory() -> (usize, usize, bool) {
    (
        LIVE_BYTES.load(Ordering::Relaxed),
        LIVE_LIMIT.load(Ordering::Relaxed),
        LIVE_OVER.load(Ordering::Relaxed),
    )
}

/// Wait, until `deadline`, while live memory is over its bound and some
/// read is running. At the deadline: `Err` with load shedding on
/// ([`sheds_load`]), else `Ok` (3.7 had no live-memory bound and admitted
/// the read; the memory guard's own headroom check still applies).
/// `already_counted`: this read
/// waited for live memory before (it gave a slot back after
/// [`live_memory_lets_admitted_read_run`]), so it is not counted again.
pub(crate) async fn await_live_memory(
    deadline: tokio::time::Instant,
    already_counted: bool,
) -> Result<(), ()> {
    if !LIVE_OVER.load(Ordering::Relaxed) {
        return Ok(());
    }
    let mut counted = already_counted;
    let mut queued: Option<namidb_storage::load::QueuedRead> = None;
    loop {
        // One read always runs, so the bound can never stall the engine.
        if !LIVE_OVER.load(Ordering::Relaxed) || namidb_storage::load::admitted_reads() == 0 {
            return Ok(());
        }
        if !counted {
            LIVE_WAITS.fetch_add(1, Ordering::Relaxed);
            counted = true;
        }
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return if sheds_load() { Err(()) } else { Ok(()) };
        }
        queued.get_or_insert_with(namidb_storage::load::QueuedRead::enter);
        tokio::time::sleep_until(deadline.min(now + Duration::from_millis(10))).await;
    }
}

/// The live-memory check repeated by a read that already holds its
/// slot (and so counts itself among the admitted reads): it may run unless
/// live memory is over its bound and another read is running too (one read
/// always runs, so the bound never stalls the engine).
pub(crate) fn live_memory_lets_admitted_read_run() -> bool {
    !LIVE_OVER.load(Ordering::Relaxed) || namidb_storage::load::admitted_reads() <= 1
}

/// Test hook: force the live-memory "over" flag.
#[doc(hidden)]
pub fn set_live_over_for_tests(over: bool) {
    LIVE_OVER.store(over, Ordering::Relaxed);
}

/// Reads that waited for live memory.
pub fn live_memory_waits() -> u64 {
    LIVE_WAITS.load(Ordering::Relaxed)
}

// ── the controller ──────────────────────────────────────────────────────

/// How often the controller runs.
pub(crate) const CONTROL_INTERVAL: Duration = Duration::from_secs(1);
/// CPU use below which the gate may grow.
pub(crate) const GROW_BELOW_CPU: f64 = 0.60;
/// CPU use at which the gate shrinks.
pub(crate) const SHRINK_AT_CPU: f64 = 0.85;
/// Ticks without a queue before extra slots are given back.
pub(crate) const IDLE_TICKS: u32 = 10;
/// Ticks growth stays frozen after a step that did not pay.
pub(crate) const FREEZE_TICKS: u32 = 5;

/// One controller observation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ControlInputs {
    pub cpu_busy: Option<f64>,
    /// Reads queued for a slot at some point since the last tick.
    pub queued: bool,
    pub live_over: bool,
    /// Reads per second leaving admission (EWMA).
    pub drain: Option<f64>,
    pub admitted: usize,
    pub base: usize,
    pub extra: usize,
    pub max_slots: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ControlAction {
    Hold,
    Grow(usize),
    Shrink(usize),
}

/// The controller's memory between ticks.
#[derive(Debug, Default)]
pub(crate) struct Controller {
    /// Drain rate and mean hold time when the last step up was taken.
    last_grow: Option<(f64, f64)>,
    idle_ticks: u32,
    frozen_ticks: u32,
}

impl Controller {
    pub(crate) fn decide(&mut self, input: ControlInputs) -> ControlAction {
        let limit = input.base + input.extra;
        let step = (limit / 8).max(1);
        let shrink = |n: usize| {
            if input.extra == 0 {
                ControlAction::Hold
            } else {
                ControlAction::Shrink(n.min(input.extra))
            }
        };
        self.frozen_ticks = self.frozen_ticks.saturating_sub(1);
        if input.queued {
            self.idle_ticks = 0;
        } else {
            self.idle_ticks = self.idle_ticks.saturating_add(1);
        }
        let Some(cpu) = input.cpu_busy else {
            // No CPU reading: no adaptation.
            self.last_grow = None;
            return shrink(input.extra);
        };
        if input.live_over {
            self.last_grow = None;
            return shrink(input.extra);
        }
        if cpu >= SHRINK_AT_CPU {
            self.last_grow = None;
            return shrink(step);
        }
        if !input.queued {
            self.last_grow = None;
            if self.idle_ticks >= IDLE_TICKS {
                return shrink(step);
            }
            return ControlAction::Hold;
        }
        if cpu >= GROW_BELOW_CPU || limit >= input.max_slots || self.frozen_ticks > 0 {
            return ControlAction::Hold;
        }
        let drain = input.drain.unwrap_or(0.0);
        let hold = if drain > 0.0 {
            input.admitted as f64 / drain
        } else {
            f64::INFINITY
        };
        if let Some((drain_before, hold_before)) = self.last_grow {
            // The last step added slots but not throughput: each read only
            // got slower (a shared resource is the limit, not the slots).
            if drain < drain_before * 1.03 && hold > hold_before * 1.3 {
                self.last_grow = None;
                self.frozen_ticks = FREEZE_TICKS;
                return shrink(step);
            }
        }
        self.last_grow = Some((drain, hold));
        ControlAction::Grow(step.min(input.max_slots - limit))
    }
}

static SLOT_GROWS: AtomicU64 = AtomicU64::new(0);
static SLOT_SHRINKS: AtomicU64 = AtomicU64::new(0);

/// (grow steps, shrink steps) the controller took.
pub fn slot_adjustments() -> (u64, u64) {
    (
        SLOT_GROWS.load(Ordering::Relaxed),
        SLOT_SHRINKS.load(Ordering::Relaxed),
    )
}

/// (base read slots, extra slots now, slots owed back, adaptive max,
/// long-class permits now).
pub fn slot_state() -> (usize, usize, usize, usize, usize) {
    let settings = settings();
    let (extra, debt) = read_gate().map_or((0, 0), |gate| (gate.extra(), gate.debt()));
    let long = long_gate().map_or(0, |gate| settings.long_slots + gate.extra());
    (
        settings.base_slots,
        extra,
        debt,
        if settings.adaptive {
            settings.max_slots
        } else {
            settings.base_slots
        },
        long,
    )
}

fn apply(action: ControlAction) {
    match action {
        ControlAction::Hold => {}
        ControlAction::Grow(n) => {
            if let Some(gate) = read_gate() {
                gate.grow(n);
                if let Some(long) = long_gate() {
                    long.grow(n);
                }
                SLOT_GROWS.fetch_add(1, Ordering::Relaxed);
            }
        }
        ControlAction::Shrink(n) => {
            if let Some(gate) = read_gate() {
                gate.shrink(n);
                if let Some(long) = long_gate() {
                    long.shrink(n);
                }
                SLOT_SHRINKS.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Memory the process may use: the governor's ceiling when one is set,
/// else physical memory or a finite container limit.
fn available_memory(governor_max: usize) -> Option<usize> {
    if governor_max > 0 {
        Some(governor_max)
    } else {
        namidb_query::system_memory_bytes()
    }
}

/// Sample live memory and update the flag.
fn sample_live(limit: Option<usize>) {
    let Some(limit_bytes) = limit else {
        LIVE_OVER.store(false, Ordering::Relaxed);
        return;
    };
    // 3.8: what the memory guard measures (the memory in use on its
    // default basis, so free memory the allocator keeps does not hold new
    // reads back), minus the caches: every cache tier, inside the maximum
    // or with a budget of its own (the vector scan pages, the vector codes,
    // the edge property pages...), all reconstructible.
    let Some(resident) = crate::memory::sample_guard_bytes() else {
        return;
    };
    let caches = namidb_storage::cache_tiers()
        .iter()
        .fold(0usize, |sum, tier| sum.saturating_add(tier.resident_bytes));
    let live = resident.saturating_sub(caches);
    LIVE_BYTES.store(live, Ordering::Relaxed);
    LIVE_LIMIT.store(limit_bytes, Ordering::Relaxed);
    let over = next_live_over(LIVE_OVER.load(Ordering::Relaxed), live, limit);
    if over != LIVE_OVER.swap(over, Ordering::Relaxed) {
        if over {
            tracing::warn!(
                live_bytes = live,
                limit_bytes,
                admitted_reads = namidb_storage::load::admitted_reads(),
                "live memory reached its bound: new reads wait for running ones to finish"
            );
        } else {
            tracing::info!(
                live_bytes = live,
                limit_bytes,
                "live memory back below its bound"
            );
        }
    }
}

/// Start the controller: every [`CONTROL_INTERVAL`] it samples live memory
/// (when bounded) and, with adaptive slots on, resizes the read gate and
/// the long-read class. Stops on `shutdown`.
pub(crate) fn spawn_controller(
    governor_max: usize,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) -> Option<tokio::task::JoinHandle<()>> {
    let settings = settings();
    let limit = live_limit_for(available_memory(governor_max), settings.live_memory_percent);
    let adaptive = settings.adaptive && read_gate().is_some();
    if limit.is_none() && !adaptive {
        return None;
    }
    if let Some(limit) = limit {
        LIVE_LIMIT.store(limit, Ordering::Relaxed);
    }
    tracing::info!(
        base_slots = settings.base_slots,
        adaptive,
        max_slots = settings.max_slots,
        long_slots = settings.long_slots,
        live_limit_bytes = limit.unwrap_or(0),
        "read admission controller started"
    );
    Some(tokio::spawn(async move {
        let mut controller = Controller::default();
        let mut tick = tokio::time::interval(CONTROL_INTERVAL);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            if *shutdown.borrow_and_update() {
                break;
            }
            tokio::select! {
                biased;
                changed = shutdown.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
                _ = tick.tick() => {
                    sample_live(limit);
                    if !adaptive {
                        continue;
                    }
                    let Some(gate) = read_gate() else { continue };
                    let queued = SATURATED_SEEN.swap(false, Ordering::Relaxed)
                        || GATE_WAITING.load(Ordering::Relaxed) > 0;
                    let action = controller.decide(ControlInputs {
                        cpu_busy: namidb_storage::load::cpu_busy_ratio(),
                        queued,
                        live_over: LIVE_OVER.load(Ordering::Relaxed),
                        drain: crate::refusal::drain_per_s(),
                        admitted: namidb_storage::load::admitted_reads(),
                        base: settings.base_slots,
                        extra: gate.extra(),
                        max_slots: settings.max_slots,
                    });
                    if action != ControlAction::Hold {
                        tracing::debug!(?action, extra = gate.extra(), "read slots adjusted");
                    }
                    apply(action);
                }
            }
        }
    }))
}

// ── counters ────────────────────────────────────────────────────────────

static ABANDONED_QUEUED: AtomicU64 = AtomicU64::new(0);

/// Reads whose client went away while they waited for admission.
pub fn abandoned_queued() -> u64 {
    ABANDONED_QUEUED.load(Ordering::Relaxed)
}

/// Refusal reasons counted by [`count_refusal`].
const REFUSAL_KEYS: [(&str, &str); 9] = [
    ("read_slots", "window"),
    ("read_slots", "expected_wait"),
    ("read_slots", "queue_full"),
    ("read_slots", "deadline_in_queue"),
    ("long", "window"),
    ("scan", "window"),
    ("namespace", "window"),
    ("memory", "live_memory"),
    ("http", "queue_full"),
];

static REFUSALS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Count one admission refusal by gate and reason.
pub(crate) fn count_refusal(gate: &str, reason: &str) {
    if let Some(i) = REFUSAL_KEYS
        .iter()
        .position(|(g, r)| *g == gate && *r == reason)
    {
        REFUSALS[i].fetch_add(1, Ordering::Relaxed);
    }
}

/// Every (gate, reason, count).
pub fn refusals() -> Vec<(&'static str, &'static str, u64)> {
    REFUSAL_KEYS
        .iter()
        .zip(REFUSALS.iter())
        .map(|((gate, reason), n)| (*gate, *reason, n.load(Ordering::Relaxed)))
        .collect()
}

/// Upper bounds (seconds) of the admission-wait histogram.
pub const WAIT_BUCKETS: [f64; 12] = [
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];
static WAIT_COUNTS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
static WAIT_SUM_MICROS: AtomicU64 = AtomicU64::new(0);

/// Observe how long an admitted read waited for admission.
pub(crate) fn observe_wait(waited: Duration) {
    let secs = waited.as_secs_f64();
    let i = WAIT_BUCKETS
        .iter()
        .position(|bound| secs <= *bound)
        .unwrap_or(WAIT_BUCKETS.len());
    WAIT_COUNTS[i].fetch_add(1, Ordering::Relaxed);
    WAIT_SUM_MICROS.fetch_add(
        u64::try_from(waited.as_micros()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
}

/// (non-cumulative bucket counts incl. +Inf, sum in seconds).
pub fn wait_histogram() -> (Vec<u64>, f64) {
    (
        WAIT_COUNTS
            .iter()
            .map(|n| n.load(Ordering::Relaxed))
            .collect(),
        WAIT_SUM_MICROS.load(Ordering::Relaxed) as f64 / 1e6,
    )
}

#[cfg(test)]
#[path = "admission_tests.rs"]
mod tests;

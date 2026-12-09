//! Cooperative cancellation for read queries (the query timeout).
//!
//! A read query's wall-clock deadline rides a tokio task-local scoped over
//! the whole execution. Because the deadline lives in this crate, the
//! CPU-bound SST decode and merge loops can probe it directly and abort a
//! single long-running operator mid-flight, not only at the query operator
//! boundaries above them (a giant single-SST decode used to run to
//! completion regardless of the deadline). The query layer scopes the
//! deadline through [`with_deadline`] and reads it through the same
//! task-local.
//!
//! When no deadline is in scope (writes, tests, the no-timeout server
//! config) every probe is a cheap task-local miss and the read path keeps
//! its baseline cost.
//!
//! The same task-local also carries an optional [`MemoryHook`]: the query
//! layer's per-query memory account. Storage reads report the rows they
//! materialise for the query through a [`RetainMeter`], and every
//! cooperative probe gives the hook a chance to stop the query (for
//! example because the process reached its memory ceiling). A hook that
//! trips surfaces as [`Error::MemoryLimit`] / [`Interrupt::MemoryLimit`].

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::error::{Error, Result};

/// What interrupted a cooperative probe: the wall clock, an operator (or
/// a client that went away), or the query's memory account.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interrupt {
    Timeout,
    Cancelled,
    /// The scoped [`MemoryHook`] refused more memory for this query.
    MemoryLimit,
}

/// A query's memory account, as seen from storage. The query layer
/// implements it and scopes it with [`with_memory_hook`]; storage never
/// needs to know the limits behind it.
pub trait MemoryHook: Send + Sync {
    /// The read is about to keep `bytes` more of materialised output for
    /// this query (rows it will hand back). Returns `false` when the query
    /// may not grow by that much; the read then stops with
    /// [`Error::MemoryLimit`].
    fn retain(&self, bytes: usize) -> bool;

    /// Called from every cooperative probe. Returns `false` when the query
    /// must stop for memory reasons that are not tied to one allocation (the
    /// process reached its ceiling). Must be cheap: rate-limit any real
    /// measurement internally.
    fn probe(&self) -> bool;

    /// `bytes` an earlier [`Self::retain`] reported were dropped (a read's
    /// transient output its consumer is done with, see [`TransientCharge`]).
    /// The default keeps them charged, as 3.5.5 did.
    fn release(&self, bytes: usize) {
        let _ = bytes;
    }

    /// 3.6 c-write: charge `bytes` the query keeps until it ends (a
    /// concurrent-write fork's staged rows and read set), unlike the
    /// transient [`Self::retain`]. Returns `false` when the query may not
    /// grow by that much. The default charges nothing (accepts).
    fn hold(&self, bytes: usize) -> bool {
        let _ = bytes;
        true
    }
}

/// Decoded rows a read holds for the query only until its consumer has
/// visited them (3.6): charged to the hook in scope when created, released
/// when dropped. A read that would push the query past its limit stops with
/// [`Error::MemoryLimit`] instead of holding the rows uncharged.
pub struct TransientCharge {
    hook: Option<Arc<dyn MemoryHook>>,
    bytes: usize,
}

impl TransientCharge {
    /// Whether creating one would charge anything (a hook is in scope).
    pub fn active() -> bool {
        current_memory_hook().is_some()
    }

    /// Charge `bytes` to the hook in scope, if any.
    pub fn new(bytes: usize) -> Result<Self> {
        let hook = current_memory_hook();
        if let Some(hook) = &hook {
            if !hook.retain(bytes) {
                hook.release(bytes);
                return Err(Error::MemoryLimit);
            }
        }
        Ok(Self { hook, bytes })
    }

    /// Charge `bytes` more (rows decoded since the last call). On refusal
    /// the charge keeps what it held before and the read must stop.
    pub fn grow(&mut self, bytes: usize) -> Result<()> {
        if let Some(hook) = &self.hook {
            if !hook.retain(bytes) {
                hook.release(bytes);
                return Err(Error::MemoryLimit);
            }
        }
        self.bytes = self.bytes.saturating_add(bytes);
        Ok(())
    }
}

impl std::fmt::Debug for TransientCharge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TransientCharge")
            .field("active", &self.hook.is_some())
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl Drop for TransientCharge {
    fn drop(&mut self) {
        if let Some(hook) = &self.hook {
            hook.release(self.bytes);
        }
    }
}

/// The guards a task runs under: an optional wall-clock deadline, an
/// optional operator-flippable cancel flag and an optional memory hook.
/// All are probed by the same ~hundred cooperative check sites, so an
/// admin cancel or a memory stop aborts exactly where a timeout would.
#[derive(Clone, Default)]
struct CancelCtx {
    deadline: Option<Instant>,
    /// `deadline` on the coarse clock's timeline, see [`coarse_deadline`];
    /// `0` when the coarse pre-check is off.
    deadline_mono_ns: u64,
    cancel: Option<Arc<AtomicBool>>,
    memory: Option<Arc<dyn MemoryHook>>,
}

impl CancelCtx {
    /// The context in scope on this task, or the empty one.
    fn current() -> Self {
        CTX.try_with(Clone::clone).unwrap_or_default()
    }
}

tokio::task_local! {
    static CTX: CancelCtx;
}

/// Run `fut` with `deadline` scoped on the current task, so any read this
/// task performs can probe it. `None` runs `fut` unguarded (an
/// already-scoped cancel flag from an enclosing [`with_cancel_flag`] stays
/// visible). A `Some` deadline inherits any enclosing cancel flag rather
/// than masking it.
pub async fn with_deadline<F: Future>(deadline: Option<Instant>, fut: F) -> F::Output {
    match deadline {
        Some(at) => {
            let ctx = CancelCtx {
                deadline: Some(at),
                deadline_mono_ns: coarse_deadline::of(at),
                ..CancelCtx::current()
            };
            CTX.scope(ctx, fut).await
        }
        None => fut.await,
    }
}

/// Run `fut` with an operator cancel flag scoped on the current task. The
/// server registers one per in-flight query; flipping it makes every
/// cooperative probe under this scope return [`Error::Cancelled`]. Inherits
/// any enclosing deadline; an inner [`with_deadline`] inherits this flag.
pub async fn with_cancel_flag<F: Future>(flag: Arc<AtomicBool>, fut: F) -> F::Output {
    let ctx = CancelCtx {
        cancel: Some(flag),
        ..CancelCtx::current()
    };
    CTX.scope(ctx, fut).await
}

/// Run `fut` with `hook` as the query's memory account (see
/// [`MemoryHook`]). Inherits any enclosing deadline and cancel flag.
/// `None` runs `fut` with whatever is already in scope.
pub async fn with_memory_hook<F: Future>(hook: Option<Arc<dyn MemoryHook>>, fut: F) -> F::Output {
    match hook {
        Some(hook) => {
            let ctx = CancelCtx {
                memory: Some(hook),
                ..CancelCtx::current()
            };
            CTX.scope(ctx, fut).await
        }
        None => fut.await,
    }
}

/// The deadline in scope, if any.
pub fn current_deadline() -> Option<Instant> {
    CTX.try_with(|ctx| ctx.deadline).ok().flatten()
}

/// The memory hook in scope, if any — for re-scoping onto a spawned task.
pub fn current_memory_hook() -> Option<Arc<dyn MemoryHook>> {
    CTX.try_with(|ctx| ctx.memory.clone()).ok().flatten()
}

/// The operator cancel flag in scope, if any — for re-scoping onto a
/// spawned task (task-locals do not cross `tokio::spawn`).
pub fn current_cancel_flag() -> Option<Arc<AtomicBool>> {
    CTX.try_with(|ctx| ctx.cancel.clone()).ok().flatten()
}

/// 3.8 W1: the identity (address) of the cancel flag in scope, without
/// cloning it ([`crate::op_timing`] keys a statement's trace by it).
pub fn current_cancel_flag_key() -> Option<usize> {
    CTX.try_with(|ctx| ctx.cancel.as_ref().map(|flag| Arc::as_ptr(flag) as usize))
        .ok()
        .flatten()
}

/// The active interrupt, if any. Operator cancel wins over the clock so the
/// surfaced error names the actual cause; the memory hook is asked last.
#[inline]
pub fn interrupted() -> Option<Interrupt> {
    CTX.try_with(|ctx| {
        if ctx
            .cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            Some(Interrupt::Cancelled)
        } else if ctx
            .deadline
            .is_some_and(|at| coarse_deadline::passed(at, ctx.deadline_mono_ns))
        {
            Some(Interrupt::Timeout)
        } else if ctx.memory.as_ref().is_some_and(|hook| !hook.probe()) {
            Some(Interrupt::MemoryLimit)
        } else {
            None
        }
    })
    .ok()
    .flatten()
}

/// `true` when a deadline, an operator cancel flag or a memory hook is
/// scoped on this task, whether or not it has fired. Lets a caller pick an
/// interruptible (slightly costlier) algorithm only when something can
/// interrupt it.
#[inline]
pub fn guarded() -> bool {
    CTX.try_with(|ctx| ctx.deadline.is_some() || ctx.cancel.is_some() || ctx.memory.is_some())
        .unwrap_or(false)
}

/// `true` when a guard is in scope and has fired (deadline passed OR the
/// query was cancelled). The historical name predates operator cancel.
#[inline]
pub fn deadline_exceeded() -> bool {
    interrupted().is_some()
}

/// `Err(Error::Timeout)` / `Err(Error::Cancelled)` when a guard in scope has
/// fired, else `Ok(())`. Call it periodically inside a long CPU-bound loop
/// so the work aborts cooperatively instead of pinning a worker until it
/// returns.
#[inline]
pub fn check() -> Result<()> {
    match interrupted() {
        None => Ok(()),
        Some(Interrupt::Timeout) => Err(Error::Timeout),
        Some(Interrupt::Cancelled) => Err(Error::Cancelled),
        Some(Interrupt::MemoryLimit) => Err(Error::MemoryLimit),
    }
}

/// Bytes a [`RetainMeter`] accumulates before it reports them to the hook.
const RETAIN_FLUSH_BYTES: usize = 256 * 1024;

/// Amortised reporting of materialised read output to the scoped
/// [`MemoryHook`]. Create one per read, call [`Self::active`] before
/// building an estimate (it is `false` without a hook, so unmetered reads
/// pay nothing), and [`Self::add`] the estimate of every row kept. The
/// hook hears about the bytes every [`RETAIN_FLUSH_BYTES`], so a read
/// overshoots a limit by at most that much.
pub struct RetainMeter {
    hook: Option<Arc<dyn MemoryHook>>,
    pending: usize,
}

impl RetainMeter {
    /// A meter bound to the hook in scope on this task, if any.
    pub fn new() -> Self {
        Self {
            hook: current_memory_hook(),
            pending: 0,
        }
    }

    /// A meter that never reports, for reads whose rows the caller does not
    /// keep (a visitor consumes them one by one).
    pub fn disabled() -> Self {
        Self {
            hook: None,
            pending: 0,
        }
    }

    /// Whether a hook is listening.
    #[inline]
    pub fn active(&self) -> bool {
        self.hook.is_some()
    }

    /// Account `bytes` more of retained output.
    #[inline]
    pub fn add(&mut self, bytes: usize) -> Result<()> {
        let Some(hook) = &self.hook else {
            return Ok(());
        };
        self.pending = self.pending.saturating_add(bytes);
        if self.pending >= RETAIN_FLUSH_BYTES {
            let pending = std::mem::take(&mut self.pending);
            if !hook.retain(pending) {
                return Err(Error::MemoryLimit);
            }
        }
        Ok(())
    }
}

impl std::fmt::Debug for RetainMeter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RetainMeter")
            .field("active", &self.hook.is_some())
            .field("pending", &self.pending)
            .finish()
    }
}

impl Default for RetainMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for RetainMeter {
    /// Report what is still pending. The result cannot be returned from
    /// here; a hook that refuses it remembers, and its next
    /// [`MemoryHook::probe`] stops the query.
    fn drop(&mut self) {
        if let Some(hook) = &self.hook {
            if self.pending > 0 {
                let _ = hook.retain(std::mem::take(&mut self.pending));
            }
        }
    }
}

/// A cheaper deadline check: the coarse monotonic clock first.
///
/// A deadline probe runs per row in some loops, and reading the precise
/// monotonic clock costs about 35 ns on a virtualised arm64 host (four
/// times the coarse clock's 8 ns, measured). The coarse clock
/// (`CLOCK_MONOTONIC_COARSE`) is the same timeline, updated once per kernel
/// tick, so it is never ahead of the precise clock and at most one tick
/// behind it. While the coarse time plus two ticks is still before the
/// deadline, the deadline cannot have passed and the precise clock is not
/// read; within the last two ticks every probe reads the precise clock, as
/// before. A deadline therefore fires exactly when it did, never earlier.
/// `NAMIDB_COARSE_DEADLINE_CLOCK=0` reads the precise clock on every probe.
mod coarse_deadline {
    use std::sync::OnceLock;
    use std::time::Instant;

    /// Environment switch; `0` / `off` / `false` turns the pre-check off.
    pub const ENV: &str = "NAMIDB_COARSE_DEADLINE_CLOCK";

    /// Twice the coarse clock's resolution, when the pre-check is usable.
    fn margin_ns() -> Option<u64> {
        static MARGIN: OnceLock<Option<u64>> = OnceLock::new();
        *MARGIN.get_or_init(|| {
            if crate::background::env_flag_off(ENV) {
                return None;
            }
            let resolution = resolution_ns()?;
            // A coarse clock slower than 10 ms per tick gains little and
            // would put most of a short deadline on the precise path.
            (resolution > 0 && resolution <= 10_000_000).then(|| resolution.saturating_mul(2))
        })
    }

    #[cfg(target_os = "linux")]
    fn resolution_ns() -> Option<u64> {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid, writable timespec.
        let rc = unsafe { libc::clock_getres(libc::CLOCK_MONOTONIC_COARSE, &mut ts) };
        (rc == 0).then(|| timespec_ns(&ts))?
    }

    #[cfg(not(target_os = "linux"))]
    fn resolution_ns() -> Option<u64> {
        None
    }

    #[cfg(target_os = "linux")]
    fn timespec_ns(ts: &libc::timespec) -> Option<u64> {
        let sec = u64::try_from(ts.tv_sec).ok()?;
        let nsec = u64::try_from(ts.tv_nsec).ok()?;
        sec.checked_mul(1_000_000_000)?.checked_add(nsec)
    }

    #[cfg(target_os = "linux")]
    fn now_ns(clock: libc::clockid_t) -> Option<u64> {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid, writable timespec.
        let rc = unsafe { libc::clock_gettime(clock, &mut ts) };
        if rc != 0 {
            return None;
        }
        timespec_ns(&ts)
    }

    /// `at` in nanoseconds of `CLOCK_MONOTONIC` (the clock `Instant` reads
    /// on Linux), or `0` when the pre-check is off or unavailable.
    pub fn of(at: Instant) -> u64 {
        #[cfg(target_os = "linux")]
        {
            if margin_ns().is_none() {
                return 0;
            }
            let Some(mono) = now_ns(libc::CLOCK_MONOTONIC) else {
                return 0;
            };
            let now = Instant::now();
            let at_ns = match at.checked_duration_since(now) {
                Some(ahead) => u64::try_from(ahead.as_nanos())
                    .ok()
                    .and_then(|ahead| mono.checked_add(ahead)),
                // Already passed: the precise check answers.
                None => None,
            };
            at_ns.unwrap_or(0)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = at;
            0
        }
    }

    /// Set when a precise read found the coarse clock lagging by more than
    /// the margin (a host whose tick stops while a task runs): the
    /// pre-check is then off for the process.
    static LAGGING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Coarse answers in a row on one thread before a precise read checks
    /// the coarse clock's lag.
    const LAG_CHECK_EVERY: u32 = 256;

    thread_local! {
        static SKIPS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// Whether `at` has passed; `at_ns` is [`of`]`(at)`.
    #[inline]
    pub fn passed(at: Instant, at_ns: u64) -> bool {
        #[cfg(target_os = "linux")]
        if at_ns != 0 && !LAGGING.load(std::sync::atomic::Ordering::Relaxed) {
            if let (Some(margin), Some(coarse)) =
                (margin_ns(), now_ns(libc::CLOCK_MONOTONIC_COARSE))
            {
                if coarse.saturating_add(margin) < at_ns {
                    let skips = SKIPS.with(|cell| {
                        let next = cell.get().wrapping_add(1);
                        cell.set(next);
                        next
                    });
                    if !skips.is_multiple_of(LAG_CHECK_EVERY) {
                        return false;
                    }
                    // Every so often: confirm the coarse clock keeps up.
                    if let Some(precise) = now_ns(libc::CLOCK_MONOTONIC) {
                        if precise.saturating_sub(coarse) > margin / 2 * 3 {
                            LAGGING.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            }
        }
        let _ = at_ns;
        Instant::now() >= at
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::time::Duration;

        #[test]
        fn never_fires_early_and_fires_once_passed() {
            let soon = Instant::now() + Duration::from_millis(30);
            let at_ns = of(soon);
            while Instant::now() < soon {
                // The deadline may pass while the probe runs; a probe that
                // fires must have seen it pass.
                if passed(soon, at_ns) {
                    assert!(Instant::now() >= soon, "fired before the deadline");
                }
            }
            assert!(passed(soon, at_ns));
            // A deadline already behind us has no coarse value and fires.
            let past = Instant::now() - Duration::from_millis(1);
            assert_eq!(of(past), 0);
            assert!(passed(past, of(past)));
            // Far ahead: not passed (the coarse pre-check answers).
            let later = Instant::now() + Duration::from_secs(60);
            assert!(!passed(later, of(later)));
        }

        #[cfg(target_os = "linux")]
        #[test]
        fn the_coarse_clock_is_never_ahead_of_the_precise_one() {
            for _ in 0..10_000 {
                let coarse = now_ns(libc::CLOCK_MONOTONIC_COARSE).unwrap();
                let precise = now_ns(libc::CLOCK_MONOTONIC).unwrap();
                assert!(coarse <= precise);
            }
        }
    }
}

/// How many rows a decode/merge loop processes between deadline probes.
/// Probing every row would put an `Instant::now()` on the hot path; a power
/// of two lets the compiler turn the modulus into a mask.
pub const CHECK_STRIDE: usize = 1024;

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn guarded_reports_any_scoped_guard() {
        assert!(!guarded(), "no guard outside a scope");
        with_deadline(None, async { assert!(!guarded()) }).await;
        let later = Instant::now() + Duration::from_secs(60);
        with_deadline(Some(later), async {
            assert!(guarded());
            assert!(check().is_ok(), "an unexpired deadline has not fired");
        })
        .await;
        let flag = Arc::new(AtomicBool::new(false));
        with_cancel_flag(flag.clone(), async {
            assert!(guarded());
            assert!(check().is_ok());
            flag.store(true, Ordering::Relaxed);
            assert!(matches!(check(), Err(Error::Cancelled)));
        })
        .await;
    }
}

// ---------------------------------------------------------------------------
// Cooperative time slices

/// Env knob: microseconds a read may run on its thread between cooperative
/// yields (default 2000). `0` turns the yields off (3.5.4).
pub const COOPERATIVE_SLICE_ENV: &str = "NAMIDB_COOPERATIVE_SLICE_US";

const DEFAULT_COOPERATIVE_SLICE_US: u64 = 2_000;
/// Test override of the slice: `u64::MAX` none, otherwise microseconds.
static SLICE_OVERRIDE_US: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);
static COOPERATIVE_YIELDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// When this thread last resumed after a cooperative yield (or first
    /// asked).
    static SLICE_STARTED: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

/// Test hook: the slice in microseconds (`Some(0)` off, `None` restores
/// [`COOPERATIVE_SLICE_ENV`]). Process-wide.
#[doc(hidden)]
pub fn set_cooperative_slice_for_tests(micros: Option<u64>) {
    SLICE_OVERRIDE_US.store(micros.unwrap_or(u64::MAX), Ordering::Relaxed);
}

fn cooperative_slice() -> Option<std::time::Duration> {
    let micros = match SLICE_OVERRIDE_US.load(Ordering::Relaxed) {
        u64::MAX => {
            static SLICE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            *SLICE.get_or_init(|| {
                std::env::var(COOPERATIVE_SLICE_ENV)
                    .ok()
                    .and_then(|value| value.trim().parse().ok())
                    .unwrap_or(DEFAULT_COOPERATIVE_SLICE_US)
            })
        }
        forced => forced,
    };
    (micros > 0).then(|| std::time::Duration::from_micros(micros))
}

/// Cooperative yields taken so far (process total).
pub fn cooperative_yields() -> u64 {
    COOPERATIVE_YIELDS.load(Ordering::Relaxed)
}

/// Yield to the executor when this thread has run longer than its slice
/// (`NAMIDB_COOPERATIVE_SLICE_US`, 2 ms) since it last yielded here.
///
/// Decode loops whose reads hit the range cache complete without ever
/// returning `Pending`, so a statement that races two reads on one thread
/// (a seek next to a speculative column read) would otherwise run one
/// read's whole decode before the other sees its fetches complete. A yield
/// costs a wake and a re-poll; with nothing else to run it resumes at once.
pub async fn yield_if_slice_spent() {
    let Some(slice) = cooperative_slice() else {
        return;
    };
    let now = Instant::now();
    let started = SLICE_STARTED.with(|cell| match cell.get() {
        Some(started) => started,
        None => {
            cell.set(Some(now));
            now
        }
    });
    if now.saturating_duration_since(started) < slice {
        return;
    }
    COOPERATIVE_YIELDS.fetch_add(1, Ordering::Relaxed);
    tokio::task::yield_now().await;
    SLICE_STARTED.with(|cell| cell.set(Some(Instant::now())));
}

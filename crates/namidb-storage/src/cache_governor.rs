//! Elastic cache budget (3.8).
//!
//! [`crate::cache_budget`] gives every tier of `NAMIDB_CACHE_MAX_BYTES` a
//! fixed share. A workload rarely needs every tier at once: a search-only
//! process leaves the node-view and graph-topology (CSR) shares empty while
//! its range pages and decoded posting blocks evict (in the 3-node load
//! test's text cell, 17 GiB of a 24 GiB cache maximum sat idle while the
//! range tier was full).
//! The governor here lets four tiers lend and borrow inside the same sum:
//!
//! | tier          | how it is resized                                  |
//! |---------------|----------------------------------------------------|
//! | `range_pages` | the RAM tier of the range cache (Foyer `resize`)   |
//! | `text_blocks` | decoded full-text blocks (evicts down at once)     |
//! | `node_views`  | decoded node views (on a replica: its followers')  |
//! | `adjacency`   | graph-topology CSRs                                |
//!
//! Every [`NAMIDB_CACHE_REBALANCE_MS`](CACHE_REBALANCE_MS_ENV) (1 s) a tier
//! is *hungry* when it holds at least 90 % of its capacity and missed at
//! least `max(16, lookups / 100)` lookups since the last tick (16 when it is
//! below its planned share), or when it
//! refused an entry for size that would fit its planned share (a CSR larger
//! than a lent CSR tier: its *demand*). One hungry tier gets up to 2 % of
//! the cache maximum per tick: a hungry tier below its planned share first
//! (the plan is every tier's entitlement, whatever another tier's misses),
//! else the one whose misses cost the most (misses times a fixed per-tier
//! weight: a range-page miss is a device or object-store read, the other
//! tiers' misses are decodes). The bytes are taken in this order:
//!
//! 1. bytes no tier holds (given up by idle decay, below);
//! 2. when the hungry tier is below its planned share, bytes of tiers above
//!    theirs, evicting if need be;
//! 3. free room of the other tiers: a lender keeps the capacity the most
//!    its entries held over the last 30 s would fill to 85 % (below the
//!    90 % that makes a tier full, so lending alone never makes a lender
//!    hungry again: it takes a share back only when its entries grow), and
//!    is never taken below its floor (a quarter of its share) or below its
//!    demand. The 30 s peak spans several dead-generation sweeps: a tier
//!    whose use saw-tooths (superseded node views dropped every 5 s) is not
//!    lent out on each dip and taken back on each regrowth, evicting range
//!    pages every few ticks (review rS89-3, pass 2).
//!
//! The sum of the targets never exceeds the sum of the planned shares, so
//! the process bound is unchanged. A lender that fills its lowered target
//! and starts missing, or refuses an entry that fit its share, takes its
//! bytes back through rule 2 (review rS89-2/3: before, it did so only when
//! its misses outweighed the borrower's, and a CSR tier lent below one CSR
//! never filled, so it never got its share back). A tier that takes back
//! because it is full takes what brings its fill to 85 %, at most a step,
//! not a whole step whatever it needs: the excess would be lent again on
//! the next tick (review rS89-3, pass 2).
//!
//! **Idle ageing** ([`NAMIDB_CACHE_IDLE_SECS`](CACHE_IDLE_SECS_ENV), 900 s,
//! `0` = off): node views, decoded text blocks and CSRs carry the epoch of
//! their last use; a sweep every quarter of that time evicts the ones not
//! used for the whole period, while the tier holds more than its floor. The
//! RAM range tier cannot be stamped (Foyer); once per idle period its
//! target drops by a tenth of its share, down to its floor, while it missed
//! at most one lookup in a thousand, and the bytes go to the pool of rule 1.
//!
//! **Dead generations**: node views of superseded node-data generations are
//! dropped every [`NAMIDB_NODE_CACHE_DEAD_SWEEP_SECS`](NODE_CACHE_DEAD_SWEEP_SECS_ENV)
//! (5 s; see [`crate::node_cache::NodeViewCache::sweep_dead_generations`]).
//!
//! **Partial reclaim**: [`shed`] evicts part of these tiers, lowest value
//! first; the server's memory guard calls it before it clears every cache.
//!
//! `NAMIDB_CACHE_ELASTIC=off` turns lending, borrowing and the range decay
//! off (the 3.7 fixed tier shares); `NAMIDB_CACHE_RECLAIM_SHED=0` restores
//! the clear-all reclaim. Neither restores the 3.7 replica node-view sizing
//! (a share per follower, outside the cache maximum): a replica process
//! divides one share between its followers' private caches whatever the
//! switches, and always runs this thread to size them again when one is
//! released. Only the 3.7.0 image sizes them as 3.7 did.

use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::cache_budget::shared_cache_capacities;

/// `off` / `0` / `false` / `no`: fixed tier shares (3.7).
pub const CACHE_ELASTIC_ENV: &str = "NAMIDB_CACHE_ELASTIC";
/// Milliseconds between two rebalancing ticks (default 1000).
pub const CACHE_REBALANCE_MS_ENV: &str = "NAMIDB_CACHE_REBALANCE_MS";
/// Seconds without use after which a cached entry is idle (default 900;
/// `0` turns idle ageing off).
pub const CACHE_IDLE_SECS_ENV: &str = "NAMIDB_CACHE_IDLE_SECS";
/// Seconds between two sweeps of superseded node-view generations (default
/// 5, [`DEFAULT_DEAD_SWEEP_SECS`]; `0` turns them off).
pub const NODE_CACHE_DEAD_SWEEP_SECS_ENV: &str = "NAMIDB_NODE_CACHE_DEAD_SWEEP_SECS";
/// `0` / `off`: the memory guard clears every cache at once, as in 3.7,
/// instead of shedding part of the elastic tiers first.
pub const CACHE_RECLAIM_SHED_ENV: &str = "NAMIDB_CACHE_RECLAIM_SHED";

pub const DEFAULT_REBALANCE_MS: u64 = 1_000;
pub const DEFAULT_IDLE_SECS: u64 = 900;
/// 5 s: with a 30 s sweep, a workload that commits nodes every few seconds
/// kept the node-view tier full of superseded views (the test machine run in
/// the 3.8 changelog); one sweep holds each shard's lock for a scan of its
/// entries, well under a millisecond per shard.
pub const DEFAULT_DEAD_SWEEP_SECS: u64 = 5;

/// One tick moves at most `cache max / STEP_DIVISOR` (2 %).
const STEP_DIVISOR: usize = 50;
/// A tier is full at this share of its capacity.
const FULL_PERCENT: usize = 90;
/// A hungry tier missed at least this many lookups in the tick...
const MIN_HUNGRY_MISSES: u64 = 16;
/// ...and at least one lookup in this many.
const HUNGRY_MISS_RATIO: u64 = 100;
/// The range tier decays while it misses at most one lookup in this many.
const IDLE_MISS_RATIO: u64 = 1_000;
/// A lender lends only down to the capacity its entries fill to this
/// percentage. It is below [`FULL_PERCENT`], so lending never leaves a tier
/// full: it is full again only when its entries grow. (With a sixteenth of
/// free room kept, a lender ended at 93.75 %, full; a tier lent below its
/// share that kept missing a little took a step back from the borrower on
/// one tick and lent it again on the next, for good: review c1-f4.)
const LEND_FILL_PERCENT: usize = 85;
const _: () = assert!(LEND_FILL_PERCENT < FULL_PERCENT);
/// How far back a lender's peak use counts at least (rule 3): six
/// dead-generation sweeps at their default period. A longer configured
/// sweep period widens it to two periods ([`lend_window`]), so a tier whose
/// superseded views are dropped once a period is never lent on the dip.
const LEND_PEAK_WINDOW: Duration = Duration::from_secs(30);
/// A tier's floor: a quarter of its planned share.
const FLOOR_DIVISOR: usize = 4;
/// Idle decay of the range tier: a tenth of its share per idle period.
const DECAY_DIVISOR: usize = 10;
/// Idle sweeps per idle period.
const SWEEPS_PER_IDLE_PERIOD: u64 = 4;

/// An entry is idle when this many idle sweeps passed since its last use:
/// the sweeps are a quarter period apart, so at least a whole period
/// passed (`IDLE_AGE_SWEEPS - 1` full sweep intervals).
pub const IDLE_AGE_SWEEPS: u8 = 5;

/// A tier the governor resizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElasticTier {
    RangePages = 0,
    TextBlocks = 1,
    NodeViews = 2,
    Adjacency = 3,
}

/// Number of [`ElasticTier`]s.
pub const ELASTIC_TIER_COUNT: usize = 4;

impl ElasticTier {
    pub const ALL: [ElasticTier; ELASTIC_TIER_COUNT] = [
        ElasticTier::RangePages,
        ElasticTier::TextBlocks,
        ElasticTier::NodeViews,
        ElasticTier::Adjacency,
    ];

    /// The `cache_tiers` name of the tier (`node_views` also on a replica,
    /// where its share is held by `replica_node_views`).
    pub fn name(self) -> &'static str {
        match self {
            ElasticTier::RangePages => "range_pages",
            ElasticTier::TextBlocks => "text_blocks",
            ElasticTier::NodeViews => "node_views",
            ElasticTier::Adjacency => "adjacency",
        }
    }

    fn index(self) -> usize {
        self as usize
    }

    /// Relative cost of one miss. A range-page miss is a device or
    /// object-store read; a CSR miss falls back to the paged edge path;
    /// a node-view or text-block miss decodes bytes the tiers below
    /// usually hold.
    fn miss_weight(self) -> u64 {
        match self {
            ElasticTier::RangePages => 8,
            ElasticTier::Adjacency => 4,
            ElasticTier::TextBlocks | ElasticTier::NodeViews => 1,
        }
    }
}

const UNSET: usize = usize::MAX;

static TARGETS: [AtomicUsize; ELASTIC_TIER_COUNT] = [const { AtomicUsize::new(UNSET) }; 4];
/// Value (misses times weight) of each tier at the last tick, for [`shed`].
static LAST_VALUE: [AtomicU64; ELASTIC_TIER_COUNT] = [const { AtomicU64::new(0) }; 4];
static IDLE_EPOCH: AtomicU8 = AtomicU8::new(0);

static TICKS: AtomicU64 = AtomicU64::new(0);
static MOVES: AtomicU64 = AtomicU64::new(0);
static MOVED_BYTES: AtomicU64 = AtomicU64::new(0);
static DECAYS: AtomicU64 = AtomicU64::new(0);
static IDLE_SWEEPS: AtomicU64 = AtomicU64::new(0);
static IDLE_ENTRIES: AtomicU64 = AtomicU64::new(0);
static IDLE_BYTES: AtomicU64 = AtomicU64::new(0);
static DEAD_SWEEPS: AtomicU64 = AtomicU64::new(0);
static DEAD_ENTRIES: AtomicU64 = AtomicU64::new(0);
static DEAD_BYTES: AtomicU64 = AtomicU64::new(0);
static SHEDS: AtomicU64 = AtomicU64::new(0);
static SHED_BYTES: AtomicU64 = AtomicU64::new(0);

/// The idle epoch now: advanced by one per idle sweep.
#[inline]
pub fn idle_epoch() -> u8 {
    IDLE_EPOCH.load(Ordering::Relaxed)
}

/// Stamp `touched` with the idle epoch, writing only when it changed (a
/// hot entry stays a shared cache line).
#[inline]
pub fn touch(touched: &AtomicU8) {
    let now = idle_epoch();
    if touched.load(Ordering::Relaxed) != now {
        touched.store(now, Ordering::Relaxed);
    }
}

/// Whether an entry last used at epoch `touched` is idle at epoch `now`.
#[inline]
pub fn is_idle(now: u8, touched: u8) -> bool {
    now.wrapping_sub(touched) >= IDLE_AGE_SWEEPS
}

/// The capacity a governed tier enforces now: the governor's target once it
/// governs the tier, `plan` (the static share) otherwise.
#[inline]
pub fn effective_capacity(tier: ElasticTier, plan: usize) -> usize {
    match TARGETS[tier.index()].load(Ordering::Relaxed) {
        UNSET => plan,
        target => target,
    }
}

/// The governor's target for `tier`, `None` while it does not govern it.
pub fn target_bytes(tier: ElasticTier) -> Option<usize> {
    match TARGETS[tier.index()].load(Ordering::Relaxed) {
        UNSET => None,
        target => Some(target),
    }
}

fn env_off(name: &str) -> bool {
    crate::background::env_flag_off(name)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

/// Whether tiers lend and borrow (`NAMIDB_CACHE_ELASTIC`, default on).
pub fn elastic_enabled() -> bool {
    !env_off(CACHE_ELASTIC_ENV)
}

/// Whether the memory guard sheds before clearing (default on).
pub fn reclaim_shed_enabled() -> bool {
    !env_off(CACHE_RECLAIM_SHED_ENV)
}

/// What the governor did since process start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheGovernorStats {
    /// Rebalancing ticks run.
    pub ticks: u64,
    /// Ticks that moved bytes to a hungry tier.
    pub moves: u64,
    /// Bytes moved to hungry tiers.
    pub moved_bytes: u64,
    /// Idle decays of the RAM range tier.
    pub decays: u64,
    /// Idle sweeps run.
    pub idle_sweeps: u64,
    /// Entries and bytes the idle sweeps evicted.
    pub idle_entries: u64,
    pub idle_bytes: u64,
    /// Dead-generation sweeps run.
    pub dead_sweeps: u64,
    /// Node views of superseded generations the sweeps dropped.
    pub dead_entries: u64,
    pub dead_bytes: u64,
    /// Partial reclaims ([`shed`]) and the bytes they released.
    pub sheds: u64,
    pub shed_bytes: u64,
}

/// The governor's counters.
pub fn cache_governor_stats() -> CacheGovernorStats {
    let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
    CacheGovernorStats {
        ticks: load(&TICKS),
        moves: load(&MOVES),
        moved_bytes: load(&MOVED_BYTES),
        decays: load(&DECAYS),
        idle_sweeps: load(&IDLE_SWEEPS),
        idle_entries: load(&IDLE_ENTRIES),
        idle_bytes: load(&IDLE_BYTES),
        dead_sweeps: load(&DEAD_SWEEPS),
        dead_entries: load(&DEAD_ENTRIES),
        dead_bytes: load(&DEAD_BYTES),
        sheds: load(&SHEDS),
        shed_bytes: load(&SHED_BYTES),
    }
}

// ---------------------------------------------------------------------------
// The controller (pure: unit-tested with simulated tiers).

/// One tier as one tick sees it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TierView {
    /// The tier exists and serves (a tier that does not keeps its target).
    pub present: bool,
    /// Its planned share.
    pub base: usize,
    /// The lowest target it may be lent down to.
    pub floor: usize,
    /// Its target now.
    pub target: usize,
    /// The bytes its entries may fill now (the target, less fixed
    /// reservations for the range tier).
    pub capacity: usize,
    /// The bytes its entries hold.
    pub used: usize,
    /// Lookups it missed, and all its lookups, since the last tick.
    pub misses: u64,
    pub lookups: u64,
    /// Relative cost of one miss.
    pub weight: u64,
    /// Bytes of the largest entry it refused for size that would fit its
    /// planned share (`0`: none). It may not be lent below this, and is
    /// hungry while its capacity is under it.
    pub demand: usize,
    /// The most bytes its entries held over the last [`LEND_PEAK_WINDOW`]
    /// (`0`: only `used` counts). What it keeps when it lends follows this.
    pub peak_used: usize,
}

impl TierView {
    fn hungry(&self) -> bool {
        self.present
            && ((self.capacity > 0
                && self.used.saturating_mul(100) >= self.capacity.saturating_mul(FULL_PERCENT)
                && self.misses >= self.hungry_misses())
                || self.demand > self.capacity)
    }

    /// Misses per tick that make a full tier hungry: `max(16, lookups /
    /// 100)`, or just 16 for a tier below its planned share, which takes
    /// back what it lent as soon as it fills and misses (a lender at 97 %
    /// of its share missing under 1 % of its lookups stayed there for good).
    fn hungry_misses(&self) -> u64 {
        if self.target < self.base {
            MIN_HUNGRY_MISSES
        } else {
            MIN_HUNGRY_MISSES.max(self.lookups / HUNGRY_MISS_RATIO)
        }
    }

    /// Hungry below its planned share: it borrows before any other tier.
    fn owed(&self) -> bool {
        self.hungry() && self.target < self.base
    }

    fn value(&self) -> u64 {
        self.misses.saturating_mul(self.weight)
    }

    /// The capacity its entries would fill to [`LEND_FILL_PERCENT`] at their
    /// recent peak: what it keeps when it lends.
    fn lend_keep(&self) -> usize {
        self.used
            .max(self.peak_used)
            .saturating_mul(100)
            .div_ceil(LEND_FILL_PERCENT)
    }
}

/// A tier's use over the last ticks ([`LEND_PEAK_WINDOW`]).
#[derive(Debug, Default)]
struct UsedWindow {
    recent: std::collections::VecDeque<usize>,
}

impl UsedWindow {
    /// Record `used` and return the most of the last `ticks` (at least this
    /// one).
    fn observe(&mut self, used: usize, ticks: usize) -> usize {
        self.recent.push_back(used);
        while self.recent.len() > ticks.max(1) {
            self.recent.pop_front();
        }
        self.recent.iter().copied().max().unwrap_or(used)
    }
}

/// How far back a lender's peak use counts: [`LEND_PEAK_WINDOW`], or two
/// dead-generation sweep periods when that is longer (with a 45 s period a
/// 30 s window lent the tier out on every dip and took it back on the
/// regrowth: 45 range drops in 2,000 ticks in the saw-tooth model).
fn lend_window(dead_sweep: Option<Duration>) -> Duration {
    LEND_PEAK_WINDOW.max(dead_sweep.map_or(Duration::ZERO, |period| period.saturating_mul(2)))
}

/// Ticks in [`lend_window`] at one tick per `tick`.
fn lend_window_ticks(tick: Duration, dead_sweep: Option<Duration>) -> usize {
    (lend_window(dead_sweep).as_millis() / tick.as_millis().max(1)).max(1) as usize
}

/// One rebalancing step: the new targets, or `None` when nothing moves.
/// Moves at most `step` bytes to one hungry tier (one below its planned
/// share first, else the most valuable), from the unassigned pool, then (up
/// to its planned share) from tiers above theirs, then from the free room of
/// the others; see the module docs.
pub(crate) fn rebalance(tiers: &[TierView], step: usize) -> Option<Vec<usize>> {
    let (borrower, _) = tiers
        .iter()
        .enumerate()
        .filter(|(_, tier)| tier.hungry())
        .max_by(|(a, x), (b, y)| {
            (x.owed(), x.value())
                .cmp(&(y.owed(), y.value()))
                .then(b.cmp(a))
        })?;
    let mut targets: Vec<usize> = tiers.iter().map(|tier| tier.target).collect();
    let total_base: usize = tiers.iter().map(|tier| tier.base).sum();
    let assigned: usize = targets.iter().sum();
    let mut want = step;
    let mut got = total_base.saturating_sub(assigned).min(want);
    want -= got;

    let owed = tiers[borrower]
        .base
        .saturating_sub(targets[borrower].saturating_add(got));
    // A tier hungry because it is full (not for a refused entry) takes back
    // from tiers above their share what brings its fill to
    // LEND_FILL_PERCENT, not a whole step: those bytes are evicted from the
    // other tier, and the rest would be lent again on the next tick
    // (review rS89-3, pass 2).
    let owed = match &tiers[borrower] {
        tier if tier.demand <= tier.capacity => {
            owed.min(tier.lend_keep().saturating_sub(tier.capacity).max(1))
        }
        _ => owed,
    };
    if want > 0 && owed > 0 {
        let mut owed = owed;
        let mut over: Vec<usize> = (0..tiers.len())
            .filter(|&j| j != borrower && targets[j] > tiers[j].base)
            .collect();
        over.sort_by_key(|&j| std::cmp::Reverse(targets[j] - tiers[j].base));
        for j in over {
            let amount = (targets[j] - tiers[j].base).min(owed).min(want);
            targets[j] -= amount;
            got += amount;
            want -= amount;
            owed -= amount;
            if want == 0 || owed == 0 {
                break;
            }
        }
    }

    if want > 0 {
        let lendable = |j: usize, target: usize| -> usize {
            let tier = &tiers[j];
            let free = tier.capacity.saturating_sub(tier.lend_keep());
            free.min(target.saturating_sub(tier.floor.max(tier.demand)))
        };
        let mut lenders: Vec<usize> = (0..tiers.len())
            .filter(|&j| j != borrower && tiers[j].present && !tiers[j].hungry())
            .filter(|&j| lendable(j, targets[j]) > 0)
            .collect();
        lenders.sort_by_key(|&j| std::cmp::Reverse(lendable(j, targets[j])));
        for j in lenders {
            let amount = lendable(j, targets[j]).min(want);
            targets[j] -= amount;
            got += amount;
            want -= amount;
            if want == 0 {
                break;
            }
        }
    }

    if got == 0 {
        return None;
    }
    targets[borrower] += got;
    Some(targets)
}

/// The idle decay of a tier that cannot age its entries: its new target
/// when it missed at most one lookup in [`IDLE_MISS_RATIO`] over a whole
/// idle period, `None` otherwise.
pub(crate) fn idle_decay(tier: &TierView, misses: u64, lookups: u64) -> Option<usize> {
    if !tier.present || tier.target <= tier.floor {
        return None;
    }
    if misses.saturating_mul(IDLE_MISS_RATIO) > lookups {
        return None;
    }
    Some(
        tier.target
            .saturating_sub((tier.base / DECAY_DIVISOR).max(1))
            .max(tier.floor),
    )
}

// ---------------------------------------------------------------------------
// The tiers.

/// What the governor reads of a tier.
#[derive(Debug, Clone, Copy, Default)]
struct Observation {
    capacity: usize,
    used: usize,
    /// Cumulative counters (they may go back on a replica, when a private
    /// cache is replaced; only increases count).
    misses: u64,
    lookups: u64,
    /// Bytes of the target the entries can never fill (the range tier's
    /// write buffers and persistent-index reservation).
    overhead: usize,
    /// Bytes of the largest entry refused for size that would fit the
    /// planned share (the CSR tier; `0` for the others).
    demand: usize,
}

fn base(tier: ElasticTier) -> usize {
    let plan = shared_cache_capacities();
    match tier {
        ElasticTier::RangePages => plan.range_page_capacity_bytes(),
        ElasticTier::TextBlocks => plan.text_block_capacity_bytes(),
        ElasticTier::NodeViews => plan.node_view_capacity_bytes(),
        ElasticTier::Adjacency => plan.adjacency_capacity_bytes(),
    }
}

fn observe(tier: ElasticTier) -> Option<Observation> {
    match tier {
        ElasticTier::RangePages => crate::range_cache::shared_range_cache_elastic_view().map(
            |(budget, capacity, used, misses, lookups)| Observation {
                capacity,
                used,
                misses,
                lookups,
                overhead: budget.saturating_sub(capacity),
                demand: 0,
            },
        ),
        ElasticTier::TextBlocks => {
            #[cfg(feature = "text-index")]
            {
                use crate::sst::text::v4 as text;
                if !text::text_block_cache_env_enabled() {
                    return None;
                }
                let (hits, misses) = text::text_block_cache_counts();
                Some(Observation {
                    capacity: text::text_block_cache_budget_bytes(),
                    used: text::text_block_cache_bytes(),
                    misses,
                    lookups: hits.saturating_add(misses),
                    overhead: 0,
                    demand: 0,
                })
            }
            #[cfg(not(feature = "text-index"))]
            {
                None
            }
        }
        ElasticTier::NodeViews => {
            if crate::cache_budget::replica_process() {
                let (capacity, used, misses, lookups) =
                    crate::follower::private_node_cache_elastic_view();
                Some(Observation {
                    capacity: crate::follower::private_node_cache_share().max(capacity),
                    used,
                    misses,
                    lookups,
                    overhead: 0,
                    demand: 0,
                })
            } else {
                crate::node_cache::shared_node_cache().map(|cache| {
                    let misses = cache.misses();
                    Observation {
                        capacity: cache.capacity_bytes(),
                        used: cache.used_bytes(),
                        misses,
                        lookups: misses.saturating_add(cache.hits()),
                        overhead: 0,
                        demand: 0,
                    }
                })
            }
        }
        ElasticTier::Adjacency => crate::adjacency::shared_adjacency_cache().map(|cache| {
            let misses = cache.misses();
            Observation {
                capacity: cache.capacity_bytes(),
                used: cache.used_bytes(),
                misses,
                lookups: misses.saturating_add(cache.hits()),
                overhead: 0,
                demand: cache.size_demand(base(ElasticTier::Adjacency)),
            }
        }),
    }
}

/// Set `tier`'s target and resize it to it.
fn apply(tier: ElasticTier, target: usize) {
    TARGETS[tier.index()].store(target, Ordering::Relaxed);
    match tier {
        ElasticTier::RangePages => {
            crate::range_cache::set_shared_range_cache_ram_budget(target);
        }
        ElasticTier::TextBlocks => {
            #[cfg(feature = "text-index")]
            crate::sst::text::v4::trim_text_block_cache();
        }
        ElasticTier::NodeViews => {
            if crate::cache_budget::replica_process() {
                crate::follower::set_private_node_cache_share(target);
            } else if let Some(cache) = crate::node_cache::shared_node_cache() {
                cache.set_capacity(target);
            }
        }
        ElasticTier::Adjacency => {
            if let Some(cache) = crate::adjacency::shared_adjacency_cache() {
                cache.set_capacity(target);
            }
        }
    }
}

/// Evict about `bytes` of `tier` and keep its target. Returns the bytes
/// released.
fn shed_tier(tier: ElasticTier, bytes: usize) -> usize {
    match tier {
        ElasticTier::RangePages => crate::range_cache::shed_shared_range_cache_memory(bytes),
        ElasticTier::TextBlocks => {
            #[cfg(feature = "text-index")]
            {
                crate::sst::text::v4::shed_text_block_cache(bytes)
            }
            #[cfg(not(feature = "text-index"))]
            {
                0
            }
        }
        ElasticTier::NodeViews => {
            if crate::cache_budget::replica_process() {
                let live = crate::follower::live_private_node_caches();
                let each = bytes.div_ceil(live.len().max(1));
                live.iter().map(|cache| cache.shed(each)).sum()
            } else {
                crate::node_cache::shared_node_cache().map_or(0, |cache| cache.shed(bytes))
            }
        }
        ElasticTier::Adjacency => {
            crate::adjacency::shared_adjacency_cache().map_or(0, |cache| cache.shed(bytes))
        }
    }
}

/// Evict the idle entries of the tiers that age per entry, above each
/// tier's floor. Returns `(entries, bytes)`.
fn evict_idle_entries() -> (usize, usize) {
    let floor = |tier: ElasticTier| base(tier) / FLOOR_DIVISOR;
    let mut total = (0usize, 0usize);
    let mut add = |(entries, bytes): (usize, usize)| {
        total.0 += entries;
        total.1 = total.1.saturating_add(bytes);
    };
    #[cfg(feature = "text-index")]
    add(crate::sst::text::v4::evict_idle_text_blocks(floor(
        ElasticTier::TextBlocks,
    )));
    if crate::cache_budget::replica_process() {
        let live = crate::follower::live_private_node_caches();
        let each = floor(ElasticTier::NodeViews) / live.len().max(1);
        for cache in live {
            add(cache.evict_idle(each));
        }
    } else if let Some(cache) = crate::node_cache::shared_node_cache() {
        add(cache.evict_idle(floor(ElasticTier::NodeViews)));
    }
    if let Some(cache) = crate::adjacency::shared_adjacency_cache() {
        add(cache.evict_idle(floor(ElasticTier::Adjacency)));
    }
    total
}

/// Drop node views of superseded generations from the shared cache and
/// every follower-private one. Returns `(entries, bytes)`.
pub fn sweep_dead_node_generations() -> (usize, usize) {
    let mut total = (0usize, 0usize);
    let caches = crate::node_cache::shared_node_cache()
        .into_iter()
        .chain(crate::follower::live_private_node_caches());
    for cache in caches {
        let (entries, bytes) = cache.sweep_dead_generations();
        total.0 += entries;
        total.1 = total.1.saturating_add(bytes);
    }
    DEAD_SWEEPS.fetch_add(1, Ordering::Relaxed);
    DEAD_ENTRIES.fetch_add(total.0 as u64, Ordering::Relaxed);
    DEAD_BYTES.fetch_add(total.1 as u64, Ordering::Relaxed);
    total
}

/// Evict about `bytes` from the elastic tiers, the least valuable first
/// (at most half of what each holds), and keep their targets (3.8, partial
/// reclaim). The memory guard calls it before it clears every cache.
/// Returns the bytes released (`0` when `NAMIDB_CACHE_RECLAIM_SHED=0`).
pub fn shed(bytes: usize) -> usize {
    if !reclaim_shed_enabled() || bytes == 0 {
        return 0;
    }
    let mut order: Vec<(u64, ElasticTier, usize)> = ElasticTier::ALL
        .iter()
        .filter_map(|&tier| {
            observe(tier).map(|seen| {
                (
                    LAST_VALUE[tier.index()].load(Ordering::Relaxed),
                    tier,
                    seen.used,
                )
            })
        })
        .collect();
    order.sort_by_key(|(value, tier, _)| (*value, tier.index()));
    let mut left = bytes;
    let mut released = 0usize;
    for (_, tier, used) in order {
        if left == 0 {
            break;
        }
        let take = left.min(used / 2);
        if take == 0 {
            continue;
        }
        let freed = shed_tier(tier, take);
        released = released.saturating_add(freed);
        left = left.saturating_sub(freed);
    }
    SHEDS.fetch_add(1, Ordering::Relaxed);
    SHED_BYTES.fetch_add(released as u64, Ordering::Relaxed);
    released
}

// ---------------------------------------------------------------------------
// The governor thread.

#[derive(Default)]
struct Governor {
    /// Counters at the last tick, per tier.
    last: [Option<(u64, u64)>; ELASTIC_TIER_COUNT],
    /// Counters at the start of the current idle period, per tier.
    period: [Option<(u64, u64)>; ELASTIC_TIER_COUNT],
    /// Each tier's use over the last [`lend_window`].
    used: [UsedWindow; ELASTIC_TIER_COUNT],
    /// Ticks in [`lend_window`].
    window_ticks: usize,
}

impl Governor {
    fn new(tick: Duration, dead_sweep: Option<Duration>) -> Self {
        Self {
            window_ticks: lend_window_ticks(tick, dead_sweep),
            ..Self::default()
        }
    }

    fn views(&mut self, observed: &[Option<Observation>; ELASTIC_TIER_COUNT]) -> Vec<TierView> {
        ElasticTier::ALL
            .iter()
            .map(|&tier| {
                let index = tier.index();
                let base = base(tier);
                let target = effective_capacity(tier, base);
                let Some(seen) = observed[index] else {
                    self.last[index] = None;
                    self.used[index] = UsedWindow::default();
                    return TierView {
                        base,
                        target,
                        ..TierView::default()
                    };
                };
                let (misses, lookups) = match self.last[index] {
                    Some((misses, lookups)) => (
                        seen.misses.saturating_sub(misses),
                        seen.lookups.saturating_sub(lookups),
                    ),
                    None => (0, 0),
                };
                self.last[index] = Some((seen.misses, seen.lookups));
                let mut floor = base / FLOOR_DIVISOR;
                if seen.overhead > 0 {
                    // The range tier keeps its write buffers and index
                    // reservation plus an eighth of its share for pages.
                    floor = floor.max(seen.overhead.saturating_add(base / 8));
                }
                let view = TierView {
                    present: base > 0,
                    base,
                    floor: floor.min(base),
                    target,
                    capacity: seen.capacity,
                    used: seen.used,
                    misses,
                    lookups,
                    weight: tier.miss_weight(),
                    demand: seen.demand.min(base),
                    peak_used: self.used[index].observe(seen.used, self.window_ticks),
                };
                LAST_VALUE[index].store(view.value(), Ordering::Relaxed);
                view
            })
            .collect()
    }

    fn tick(&mut self, elastic: bool) {
        TICKS.fetch_add(1, Ordering::Relaxed);
        if crate::cache_budget::replica_process() {
            // A follower that closed leaves its part of the share to the
            // others.
            crate::follower::rebalance_private_node_caches();
        }
        let observed = ElasticTier::ALL.map(observe);
        let views = self.views(&observed);
        if !elastic {
            return;
        }
        // A target that did not reach its tier (a range cache whose
        // deferred open finished after the target was set) is applied again.
        for (tier, view) in ElasticTier::ALL.iter().zip(&views) {
            if let (true, Some(target), Some(seen)) =
                (view.present, target_bytes(*tier), observed[tier.index()])
            {
                if seen.capacity.saturating_add(seen.overhead) != target {
                    apply(*tier, target);
                }
            }
        }
        let step = (shared_cache_capacities().max_bytes / STEP_DIVISOR).max(1);
        if let Some(targets) = rebalance(&views, step) {
            let mut moved = 0usize;
            for ((tier, view), target) in ElasticTier::ALL.iter().zip(&views).zip(&targets) {
                if *target < view.target {
                    apply(*tier, *target);
                }
            }
            for ((tier, view), target) in ElasticTier::ALL.iter().zip(&views).zip(&targets) {
                if *target > view.target {
                    moved += target - view.target;
                    apply(*tier, *target);
                }
            }
            MOVES.fetch_add(1, Ordering::Relaxed);
            MOVED_BYTES.fetch_add(moved as u64, Ordering::Relaxed);
            tracing::debug!(?targets, moved, "elastic cache budget moved bytes");
        }
    }

    /// One idle sweep; every [`SWEEPS_PER_IDLE_PERIOD`]th also decays the
    /// range tier when it stayed idle over the period.
    fn idle_sweep(&mut self, elastic: bool) {
        IDLE_EPOCH.fetch_add(1, Ordering::Relaxed);
        let sweeps = IDLE_SWEEPS.fetch_add(1, Ordering::Relaxed) + 1;
        let (entries, bytes) = evict_idle_entries();
        IDLE_ENTRIES.fetch_add(entries as u64, Ordering::Relaxed);
        IDLE_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
        if !sweeps.is_multiple_of(SWEEPS_PER_IDLE_PERIOD) {
            return;
        }
        let tier = ElasticTier::RangePages;
        let index = tier.index();
        let seen = observe(tier);
        let start = std::mem::replace(
            &mut self.period[index],
            seen.map(|seen| (seen.misses, seen.lookups)),
        );
        let (Some(seen), Some((misses0, lookups0))) = (seen, start) else {
            return;
        };
        if !elastic {
            return;
        }
        let base = base(tier);
        let view = TierView {
            present: base > 0,
            base,
            floor: (base / FLOOR_DIVISOR)
                .max(seen.overhead.saturating_add(base / 8))
                .min(base),
            target: effective_capacity(tier, base),
            capacity: seen.capacity,
            used: seen.used,
            ..TierView::default()
        };
        if let Some(target) = idle_decay(
            &view,
            seen.misses.saturating_sub(misses0),
            seen.lookups.saturating_sub(lookups0),
        ) {
            apply(tier, target);
            DECAYS.fetch_add(1, Ordering::Relaxed);
            tracing::info!(
                target_bytes = target,
                "range cache RAM tier idle: target lowered by the elastic cache budget"
            );
        }
    }
}

/// Start the governor thread once per process (the server calls it at
/// boot). Nothing starts when lending, idle ageing and dead-generation
/// sweeps are all off.
pub fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let elastic = elastic_enabled();
        let tick =
            Duration::from_millis(env_u64(CACHE_REBALANCE_MS_ENV, DEFAULT_REBALANCE_MS).max(10));
        let idle_secs = env_u64(CACHE_IDLE_SECS_ENV, DEFAULT_IDLE_SECS);
        let idle_every = (idle_secs > 0)
            .then(|| Duration::from_millis((idle_secs * 1_000 / SWEEPS_PER_IDLE_PERIOD).max(1)));
        let dead_secs = env_u64(NODE_CACHE_DEAD_SWEEP_SECS_ENV, DEFAULT_DEAD_SWEEP_SECS);
        let dead_every = (dead_secs > 0).then(|| Duration::from_secs(dead_secs));
        // A replica process always runs the thread (review rS89-5): its
        // tick sizes the followers' private node-view caches again once a
        // replaced or closed one is released, whatever the switches.
        if !elastic
            && idle_every.is_none()
            && dead_every.is_none()
            && !crate::cache_budget::replica_process()
        {
            return;
        }
        tracing::info!(
            elastic,
            rebalance_ms = tick.as_millis() as u64,
            idle_secs,
            dead_generation_sweep_secs = dead_secs,
            "elastic cache budget started"
        );
        let spawned = std::thread::Builder::new()
            .name("namidb-cache-governor".into())
            .spawn(move || {
                let mut governor = Governor::new(tick, dead_every);
                let mut last_idle = Instant::now();
                let mut last_dead = Instant::now();
                loop {
                    std::thread::sleep(tick);
                    governor.tick(elastic);
                    if idle_every.is_some_and(|every| last_idle.elapsed() >= every) {
                        last_idle = Instant::now();
                        governor.idle_sweep(elastic);
                    }
                    if dead_every.is_some_and(|every| last_dead.elapsed() >= every) {
                        last_dead = Instant::now();
                        sweep_dead_node_generations();
                    }
                }
            });
        if let Err(error) = spawned {
            tracing::error!(%error, "elastic cache budget did not start");
        }
    });
}

/// Run `ticks` rebalancing ticks now, on the calling thread (tests and
/// benchmarks; the server runs them on the governor thread).
pub fn run_ticks_for_tests(ticks: usize) {
    static GOVERNOR: OnceLock<std::sync::Mutex<Governor>> = OnceLock::new();
    let mut governor = GOVERNOR
        .get_or_init(|| {
            std::sync::Mutex::new(Governor::new(
                Duration::from_millis(DEFAULT_REBALANCE_MS),
                Some(Duration::from_secs(DEFAULT_DEAD_SWEEP_SECS)),
            ))
        })
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for _ in 0..ticks {
        governor.tick(true);
    }
}

/// Run one idle sweep now (tests).
pub fn run_idle_sweep_for_tests() {
    let mut governor = Governor::default();
    governor.idle_sweep(true);
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1024 * 1024;

    fn tier(base: usize, target: usize, used: usize, misses: u64, lookups: u64) -> TierView {
        TierView {
            present: true,
            base,
            floor: base / FLOOR_DIVISOR,
            target,
            capacity: target,
            used,
            misses,
            lookups,
            weight: 1,
            demand: 0,
            peak_used: 0,
        }
    }

    fn sum(targets: &[usize]) -> usize {
        targets.iter().sum()
    }

    #[test]
    fn a_hungry_tier_borrows_free_room_and_the_sum_stays_put() {
        // range full and missing; node views mostly empty.
        let tiers = [
            tier(100 * MIB, 100 * MIB, 99 * MIB, 5_000, 20_000),
            tier(100 * MIB, 100 * MIB, 10 * MIB, 0, 1_000),
        ];
        let targets = rebalance(&tiers, 20 * MIB).expect("moves");
        assert_eq!(targets, vec![120 * MIB, 80 * MIB]);
        assert_eq!(sum(&targets), sum(&tiers.map(|t| t.target)));
    }

    #[test]
    fn a_lender_never_goes_below_its_floor_or_its_free_room() {
        let mut lender = tier(100 * MIB, 30 * MIB, 0, 0, 0);
        let borrower = tier(100 * MIB, 170 * MIB, 170 * MIB, 1_000, 1_000);
        let targets = rebalance(&[borrower, lender], 50 * MIB).expect("moves");
        // Floor 25 MiB: only 5 MiB left to lend.
        assert_eq!(targets, vec![175 * MIB, 25 * MIB]);
        // A lender whose room is in use lends nothing.
        lender.target = 60 * MIB;
        lender.capacity = 60 * MIB;
        lender.used = 58 * MIB;
        assert_eq!(rebalance(&[borrower, lender], 50 * MIB), None);
    }

    #[test]
    fn a_tier_below_its_share_takes_it_back_even_from_a_full_borrower() {
        // Node views lent 40 MiB to range, then filled what they kept.
        let range = tier(100 * MIB, 140 * MIB, 140 * MIB, 100, 10_000);
        let mut nodes = tier(100 * MIB, 60 * MIB, 60 * MIB, 500, 2_000);
        nodes.weight = 1;
        let range_heavy = TierView { weight: 8, ..range };
        // Range misses are worth more, but the nodes are below their share
        // and hungry: they take it back first (review rS89-3: they used to
        // wait until range stopped missing, which on a dataset larger than
        // the cache is never).
        let targets = rebalance(&[range_heavy, nodes], 10 * MIB).expect("moves");
        assert_eq!(targets, vec![130 * MIB, 70 * MIB]);
        // When range stops missing, the nodes take their share back, 10 MiB
        // per tick, up to their base and no further.
        let calm = TierView {
            misses: 0,
            ..range_heavy
        };
        let targets = rebalance(&[calm, nodes], 10 * MIB).expect("moves");
        assert_eq!(targets, vec![130 * MIB, 70 * MIB]);
        let nodes_near = TierView {
            target: 95 * MIB,
            capacity: 95 * MIB,
            used: 95 * MIB,
            ..nodes
        };
        let calm = TierView {
            target: 105 * MIB,
            capacity: 105 * MIB,
            used: 105 * MIB,
            ..calm
        };
        let targets = rebalance(&[calm, nodes_near], 10 * MIB).expect("moves");
        assert_eq!(targets, vec![100 * MIB, 100 * MIB]);
    }

    #[test]
    fn the_most_valuable_hungry_tier_borrows_and_the_pool_goes_first() {
        let mut range = tier(100 * MIB, 80 * MIB, 80 * MIB, 100, 1_000);
        range.weight = 8;
        let text = tier(50 * MIB, 50 * MIB, 50 * MIB, 600, 6_000);
        let idle = tier(100 * MIB, 100 * MIB, 0, 0, 0);
        // Pool: 20 MiB (range decayed). Range is worth 800, text 600.
        let targets = rebalance(&[range, text, idle], 30 * MIB).expect("moves");
        assert_eq!(targets, vec![110 * MIB, 50 * MIB, 90 * MIB]);
        assert!(sum(&targets) <= 250 * MIB);
    }

    #[test]
    fn nothing_moves_without_a_hungry_tier() {
        // Full but not missing; missing but not full; missing too little.
        let a = tier(100 * MIB, 100 * MIB, 100 * MIB, 0, 1_000);
        let b = tier(100 * MIB, 100 * MIB, 50 * MIB, 1_000, 1_000);
        let c = tier(100 * MIB, 100 * MIB, 100 * MIB, 15, 15);
        let d = tier(100 * MIB, 100 * MIB, 100 * MIB, 50, 100_000);
        assert_eq!(rebalance(&[a, b, c, d], 10 * MIB), None);
    }

    #[test]
    fn simulated_tiers_converge_without_oscillating_and_respect_floors() {
        // Two tiers with fixed working sets: range wants 180, nodes 40, of
        // 100 + 100. Each tick a tier misses in proportion to its shortfall.
        let base = 100 * MIB;
        let wants = [180 * MIB, 40 * MIB];
        let mut targets = [base, base];
        let mut history = Vec::new();
        for _ in 0..200 {
            let views: Vec<TierView> = (0..2)
                .map(|i| {
                    let used = wants[i].min(targets[i]);
                    let short = wants[i].saturating_sub(targets[i]);
                    let misses = (short / MIB) as u64 * 100;
                    TierView {
                        weight: if i == 0 { 8 } else { 1 },
                        ..tier(base, targets[i], used, misses, 10_000)
                    }
                })
                .collect();
            if let Some(next) = rebalance(&views, 4 * MIB) {
                targets = [next[0], next[1]];
            }
            assert!(targets[0] + targets[1] <= 2 * base);
            assert!(targets[1] >= base / FLOOR_DIVISOR);
            history.push(targets);
        }
        // Range got everything nodes did not need, less the lender margin.
        let last = history.last().unwrap();
        assert!(last[0] >= 150 * MIB, "{last:?}");
        assert!(last[1] >= 40 * MIB, "{last:?}");
        // Settled: the last 50 ticks did not move.
        assert!(history[150..].iter().all(|t| t == last), "{history:?}");
    }

    #[test]
    fn idle_decay_cuts_a_tenth_down_to_the_floor_only_while_misses_stay_rare() {
        let t = tier(100 * MIB, 100 * MIB, 100 * MIB, 0, 0);
        assert_eq!(idle_decay(&t, 0, 0), Some(90 * MIB));
        assert_eq!(idle_decay(&t, 1, 1_000), Some(90 * MIB));
        assert_eq!(idle_decay(&t, 2, 1_000), None);
        let low = tier(100 * MIB, 30 * MIB, 30 * MIB, 0, 0);
        assert_eq!(idle_decay(&low, 0, 0), Some(25 * MIB));
        let floor = tier(100 * MIB, 25 * MIB, 25 * MIB, 0, 0);
        assert_eq!(idle_decay(&floor, 0, 0), None);
    }

    /// Review rS89-3: node views lent down at startup (empty while range
    /// pages fill and miss) take their share back once they are full and
    /// missing, although range pages keep missing more (weight 8) on a
    /// dataset far larger than the cache; and nothing oscillates.
    #[test]
    fn lent_node_views_take_their_share_back_from_a_range_tier_that_keeps_missing() {
        let base = 100 * MIB;
        let step = 2 * base / STEP_DIVISOR;
        for (range_misses_per_mib, node_misses_per_mib) in [(100u64, 100u64), (10, 1_000)] {
            let range_wants = 10_000 * MIB;
            let node_wants = base;
            let mut targets = [base, base];
            let mut node_loaded = 0usize;
            let mut history = Vec::new();
            let mut lowest_node_target = base;
            for _ in 0..3_600 {
                // Node views warm at 1 MiB per tick.
                node_loaded = (node_loaded + MIB).min(node_wants);
                let node_used = node_loaded.min(targets[1]);
                let range_misses = ((range_wants - targets[0]) / MIB) as u64 * range_misses_per_mib;
                let node_misses = (node_wants.saturating_sub(targets[1]) / MIB) as u64
                    * node_misses_per_mib
                    + if node_loaded < node_wants { 100 } else { 0 };
                let views = [
                    TierView {
                        weight: 8,
                        ..tier(base, targets[0], targets[0], range_misses, 100_000)
                    },
                    tier(base, targets[1], node_used, node_misses, 100_000),
                ];
                if let Some(next) = rebalance(&views, step) {
                    targets = [next[0], next[1]];
                }
                assert!(targets[0] + targets[1] <= 2 * base);
                assert!(targets[1] >= base / FLOOR_DIVISOR);
                lowest_node_target = lowest_node_target.min(targets[1]);
                history.push(targets);
            }
            let last = *history.last().unwrap();
            assert!(
                lowest_node_target < base,
                "the empty node views were lent at startup: {lowest_node_target}"
            );
            assert_eq!(last, [base, base], "node views got their share back");
            assert!(
                history[1_000..].iter().all(|t| *t == last),
                "settled, no oscillation"
            );
        }
    }

    /// Review c1-f4 (second pass of rS89-3): a tier lent below its planned
    /// share whose working set is smaller than that share (60 of 100 MiB)
    /// and that keeps missing a little every tick (views invalidated by
    /// steady writes and read again, so its bytes stay flat), beside a
    /// range tier that misses on a dataset larger than the cache. Lending
    /// must not leave the lender full: before the fix it ended at 93.75 %
    /// of its capacity, took a step back from the range tier (evicting
    /// range pages), lent it again on the next tick, and so on for good.
    #[test]
    fn a_lent_tier_with_a_working_set_below_its_share_and_a_miss_trickle_settles() {
        let base = 100 * MIB;
        let step = 2 * base / STEP_DIVISOR;
        let node_working_set = 60 * MIB;
        for node_misses in [16u64, 20, 200, 2_000] {
            let mut targets = [base, base];
            let mut history = Vec::new();
            for tick in 0..3_000usize {
                // Node views warm at 1 MiB per tick up to their working set.
                let node_used = (tick * MIB).min(node_working_set).min(targets[1]);
                let views = [
                    TierView {
                        weight: 8,
                        ..tier(base, targets[0], targets[0], 100_000, 100_000)
                    },
                    tier(base, targets[1], node_used, node_misses, 100_000),
                ];
                if let Some(next) = rebalance(&views, step) {
                    targets = [next[0], next[1]];
                }
                assert!(targets[0] + targets[1] <= 2 * base);
                assert!(targets[1] >= base / FLOOR_DIVISOR);
                history.push(targets);
            }
            let last = *history.last().unwrap();
            // Warm-up is over well before tick 500 (60 ticks of filling).
            let steady = &history[500..];
            let range_drops = steady.windows(2).filter(|w| w[1][0] < w[0][0]).count();
            assert_eq!(
                range_drops,
                0,
                "{node_misses} node misses a tick: range pages evicted in steady state, last {:?} MiB",
                last.map(|t| t / MIB)
            );
            assert!(
                steady.iter().all(|t| *t == last),
                "{node_misses} node misses a tick: settled, last {:?} MiB",
                last.map(|t| t / MIB)
            );
            // The nodes keep room for their working set and are not full
            // (so not hungry); the range tier got the rest.
            assert!(last[1] >= node_working_set, "{last:?}");
            assert!(
                node_working_set * 100 < last[1] * FULL_PERCENT,
                "{node_misses}: lent nodes left full at {last:?}"
            );
            assert!(last[0] >= 125 * MIB, "{last:?}");
        }
    }

    /// Review rS89-2: the CSR tier caches whole CSRs. Lent down to its floor
    /// while empty at startup, it refuses a CSR larger than that floor but
    /// within its planned share; the refusal is demand, so the tier takes
    /// its share back while range pages keep missing, is never lent below
    /// the CSR again, and then retains it.
    #[tokio::test]
    async fn a_csr_tier_lent_below_a_csr_that_fits_its_share_takes_it_back_and_keeps_it() {
        use crate::adjacency::{AdjacencyCache, AdjacencyKey, EdgeAdjacency};
        use crate::EdgeDirection;
        let key = AdjacencyKey::new("tenants/governor", 1, "KNOWS", EdgeDirection::Forward);
        let build = || async {
            Ok(EdgeAdjacency::empty(
                "KNOWS".into(),
                EdgeDirection::Forward,
                1,
            ))
        };
        // Weight of one CSR, measured through a cache large enough for it.
        let probe = AdjacencyCache::new(64 * MIB);
        probe.get_or_build(key.clone(), build).await.unwrap();
        let csr = probe.used_bytes();
        assert!(csr > 0);
        // The planned share holds it twice over (3.7: retained).
        let share = 2 * csr;
        let cache = AdjacencyCache::new(share);
        let range_base = 100 * share;
        let step = (range_base + share) / STEP_DIVISOR;
        let views = |targets: [usize; 2], cache: &AdjacencyCache, misses: u64| {
            [
                TierView {
                    weight: 8,
                    ..tier(range_base, targets[0], targets[0], 100_000, 1_000_000)
                },
                TierView {
                    weight: 4,
                    demand: cache.size_demand(share),
                    ..tier(share, targets[1], cache.used_bytes(), misses, misses)
                },
            ]
        };
        // Startup: range pages fill and miss at once; the empty CSR tier
        // lends its free room down to its floor.
        let mut targets = [range_base, share];
        for _ in 0..50 {
            if let Some(next) = rebalance(&views(targets, &cache, 0), step) {
                targets = [next[0], next[1]];
                cache.set_capacity(targets[1]);
            }
        }
        assert_eq!(targets[1], share / FLOOR_DIVISOR, "lent at startup");
        // The CSR is built and refused: it does not fit the lent capacity.
        cache.get_or_build(key.clone(), build).await.unwrap();
        assert_eq!(cache.used_bytes(), 0, "not retained at the floor");
        assert!(cache.refused_for_size(&key), "the scheduler skips it now");
        assert_eq!(cache.size_demand(share), csr, "the refusal is demand");
        assert_eq!(cache.size_demand(csr - 1), 0, "a CSR over the share is not");
        // Range pages keep missing; the CSR tier still takes its share back.
        for _ in 0..100 {
            if let Some(next) = rebalance(&views(targets, &cache, 1_000), step) {
                targets = [next[0], next[1]];
                cache.set_capacity(targets[1]);
            }
            assert!(targets[0] + targets[1] <= range_base + share);
        }
        assert!(targets[1] >= csr, "room for the CSR again: {targets:?}");
        assert!(
            !cache.refused_for_size(&key),
            "the background scheduler builds it again once it fits"
        );
        // Built again, it is retained; nothing lends it away below the CSR.
        cache.get_or_build(key.clone(), build).await.unwrap();
        assert_eq!(cache.used_bytes(), csr, "retained");
        assert_eq!(cache.size_demand(share), 0, "retained: no demand left");
        for _ in 0..200 {
            if let Some(next) = rebalance(&views(targets, &cache, 0), step) {
                targets = [next[0], next[1]];
                cache.set_capacity(targets[1]);
            }
            assert!(targets[1] >= csr, "never lent below the resident CSR");
        }
        assert_eq!(cache.used_bytes(), csr, "still retained");
    }

    #[test]
    fn idle_age_counts_sweeps_across_the_epoch_wrap() {
        assert!(!is_idle(10, 10));
        assert!(!is_idle(14, 10));
        assert!(is_idle(15, 10));
        assert!(is_idle(2, 253));
        assert!(!is_idle(1, 253));
    }

    /// Review rS89-3 (pass 2): an owed tier full and missing takes back what
    /// brings its fill to 85 %, at most a step, not a whole step.
    #[test]
    fn an_owed_full_tier_takes_back_what_it_needs_not_a_whole_step() {
        let range = TierView {
            weight: 8,
            ..tier(100 * MIB, 140 * MIB, 140 * MIB, 100, 10_000)
        };
        let nodes = tier(100 * MIB, 60 * MIB, 59 * MIB, 500, 2_000);
        let targets = rebalance(&[range, nodes], 30 * MIB).expect("moves");
        let need = (59 * MIB * 100).div_ceil(LEND_FILL_PERCENT) - 60 * MIB;
        assert_eq!(targets, vec![140 * MIB - need, 60 * MIB + need]);
        // Next tick, with the same entries: nothing is lent back.
        let range = TierView {
            target: targets[0],
            capacity: targets[0],
            used: targets[0],
            ..range
        };
        let nodes = TierView {
            target: targets[1],
            capacity: targets[1],
            misses: 0,
            ..nodes
        };
        assert_eq!(rebalance(&[range, nodes], 30 * MIB), None);
        // A refused entry (demand) still takes up to a whole step.
        let csr = TierView {
            demand: 90 * MIB,
            ..tier(100 * MIB, 60 * MIB, 10 * MIB, 0, 0)
        };
        let range = TierView {
            weight: 8,
            ..tier(100 * MIB, 140 * MIB, 140 * MIB, 100, 10_000)
        };
        let targets = rebalance(&[range, csr], 20 * MIB).expect("moves");
        assert_eq!(targets, vec![120 * MIB, 80 * MIB]);
    }

    /// Two tiers as the governor runs them: range pages always full and
    /// missing (weight 8), and a small tier of share `small` whose entries
    /// hold `ws(tick)` (capped by its capacity), missing 2,000 a tick, with
    /// the governor's peak window. Returns (range drops after `warm`, MiB
    /// of range pages evicted after `warm`, take-backs lent again on the
    /// next tick).
    fn simulate(
        small: usize,
        step: usize,
        warm: usize,
        ws: &dyn Fn(usize) -> usize,
    ) -> (usize, usize, usize) {
        simulate_with_sweep(small, step, warm, ws, DEFAULT_DEAD_SWEEP_SECS)
    }

    /// [`simulate`] with the governor's window for a dead-generation sweep
    /// every `sweep_secs` seconds (one tick a second).
    fn simulate_with_sweep(
        small: usize,
        step: usize,
        warm: usize,
        ws: &dyn Fn(usize) -> usize,
        sweep_secs: u64,
    ) -> (usize, usize, usize) {
        let range_base = 1_000 * MIB;
        let window = lend_window_ticks(
            Duration::from_millis(DEFAULT_REBALANCE_MS),
            Some(Duration::from_secs(sweep_secs)),
        );
        let mut used_window = UsedWindow::default();
        let mut targets = [range_base, small];
        let mut history = vec![targets];
        for t in 0..4_000 {
            let used = ws(t).min(targets[1]);
            let views = [
                TierView {
                    weight: 8,
                    ..tier(range_base, targets[0], targets[0], 100_000, 100_000)
                },
                TierView {
                    peak_used: used_window.observe(used, window),
                    ..tier(small, targets[1], used, 2_000, 100_000)
                },
            ];
            if let Some(next) = rebalance(&views, step) {
                targets = [next[0], next[1]];
            }
            assert!(targets[0] + targets[1] <= range_base + small);
            history.push(targets);
        }
        let tail = &history[warm..];
        let drops = tail.windows(2).filter(|w| w[1][0] < w[0][0]).count();
        let evicted: usize = tail
            .windows(2)
            .map(|w| w[0][0].saturating_sub(w[1][0]))
            .sum();
        let relent = tail
            .windows(3)
            .filter(|w| w[1][1] > w[0][1] && w[2][1] < w[1][1])
            .count();
        (drops, evicted / MIB, relent)
    }

    /// Review rS89-3 (pass 2, skeptic probe): a lent tier whose use
    /// saw-tooths (superseded node views dropped by the dead-generation
    /// sweep every 5 ticks) was lent out on each dip and took a step back
    /// from the range tier on each regrowth: 600-800 range drops and up to
    /// 131 GiB of range pages evicted over 2,000 ticks. With the lender's
    /// 30 s peak and the capped take-back it settles; a growing working set
    /// is never lent back right after a take-back.
    #[test]
    fn a_saw_toothing_tier_settles_and_a_take_back_is_not_lent_again() {
        let mut bad = Vec::new();
        for (small, step) in [(100usize, 8usize), (12, 8), (256, 164), (2048, 164)] {
            let sb = small * MIB;
            let saw = move |t: usize| sb / 2 + (sb / 25) * (t % 5);
            let churn = move |t: usize| {
                let ws = sb * 7 / 10;
                if t.is_multiple_of(5) {
                    ws * 2 / 3
                } else {
                    ws
                }
            };
            let grow = move |t: usize| sb / 5 + (sb * 4 / 5) * t.min(3_000) / 3_000;
            let flat = move |t: usize| (t * sb / 500).min(sb * 86 / 100);
            for (name, ws, warm) in [
                ("sawtooth", &saw as &dyn Fn(usize) -> usize, 2_000),
                ("churn5", &churn, 2_000),
                ("flat86", &flat, 1_000),
            ] {
                let (drops, evicted, _) = simulate(sb, step * MIB, warm, ws);
                if (drops, evicted) != (0, 0) {
                    bad.push(format!(
                        "{name} share {small} MiB step {step} MiB: {drops} range drops, \
                         {evicted} MiB evicted"
                    ));
                }
            }
            let (_, _, relent) = simulate(sb, step * MIB, 100, &grow);
            if relent != 0 {
                bad.push(format!(
                    "growing share {small} MiB step {step} MiB: {relent} take-backs lent again"
                ));
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// The lender's peak window follows a configured dead-generation sweep
    /// period: live views at half the share, superseded views growing to
    /// 16 % of it and dropped once a period. With a fixed 30 s window a
    /// 45 s period gave 45 range drops (up to 3.9 GiB evicted) and 60 s
    /// gave 66; the window of two periods gives none.
    #[test]
    fn the_peak_window_follows_a_long_dead_sweep_period() {
        assert_eq!(lend_window(None), LEND_PEAK_WINDOW);
        assert_eq!(lend_window(Some(Duration::from_secs(5))), LEND_PEAK_WINDOW);
        assert_eq!(
            lend_window(Some(Duration::from_secs(45))),
            Duration::from_secs(90)
        );
        let mut bad = Vec::new();
        for period in [5usize, 15, 31, 45, 60, 120] {
            for (small, step) in [(100usize, 8usize), (256, 164), (2048, 164)] {
                let sb = small * MIB;
                let saw = move |t: usize| sb / 2 + (sb * 16 / 100) * (t % period) / period;
                let (drops, evicted, _) =
                    simulate_with_sweep(sb, step * MIB, 2_000, &saw, period as u64);
                if (drops, evicted) != (0, 0) {
                    bad.push(format!(
                        "period {period} s share {small} MiB step {step} MiB: {drops} range \
                         drops, {evicted} MiB evicted"
                    ));
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}

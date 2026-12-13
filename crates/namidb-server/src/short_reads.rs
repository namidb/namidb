//! The short-read lane: reads that are not point reads by the static rule
//! ([`crate::statement::plan_is_point_read`]) but that the server has seen
//! finish quickly.
//!
//! A read anchored on a lookup can still be cheap when its shape has no
//! static bound: a variable-length walk along a reply chain from one
//! message, a shortest path between two looked-up nodes, an optional match
//! around a single node. The point-read rule must refuse those (it cannot
//! bound `*0..`), so under load they waited in the read queue behind long
//! reads, seconds for a read that executes in a millisecond.
//!
//! This module learns, per statement text, whether recent executions were
//! short, and lets such reads take a bounded lane of their own while every
//! read slot is taken, exactly as point reads take theirs. The cost bound is
//! enforced, not assumed:
//!
//! - Only reads whose every leaf is a lookup (by id or an indexed property)
//!   are candidates: no label or full scan, no `UNWIND` of a parameter list,
//!   no procedure, no write ([`plan_is_anchored_read`]).
//! - A statement becomes eligible only after [`STREAK`] consecutive
//!   executions each finished within the budget (`NAMIDB_SHORT_READ_MS`,
//!   default [`DEFAULT_BUDGET_MS`]), measured from admission to the end of
//!   the read, queue time excluded.
//! - One execution over the budget, on the lane or not, resets its streak,
//!   and a lane run that is still going past the budget blocks further lane
//!   admissions of that statement at once, before it finishes.
//! - The lane has a fixed number of slots (`NAMIDB_SHORT_READ_SLOTS`,
//!   default one per CPU, at least four; `0` turns the lane off). However
//!   wrong a prediction is, at most that many reads run beyond the read
//!   slots, the same bound the point-read lane has.
//!
//! Which slot a read runs on never changes its result.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use namidb_query::LogicalPlan;

/// Consecutive executions within the budget a statement needs before it may
/// take the short-read lane.
pub(crate) const STREAK: u32 = 3;

/// Default of `NAMIDB_SHORT_READ_MS`.
pub(crate) const DEFAULT_BUDGET_MS: u64 = 50;

/// Statements remembered at once; the table is cleared when it is full (it
/// only ever holds a learning state, so forgetting costs a few queued runs).
const MAX_ENTRIES: usize = 4096;

static SHORT_READS_ON_LANE: AtomicU64 = AtomicU64::new(0);

/// Reads admitted on the short-read lane because every read slot was taken.
pub fn short_reads_on_lane() -> u64 {
    SHORT_READS_ON_LANE.load(Ordering::Relaxed)
}

fn budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let ms = std::env::var("NAMIDB_SHORT_READ_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_BUDGET_MS);
        Duration::from_millis(ms)
    })
}

/// The lane's semaphore, `None` when `NAMIDB_SHORT_READ_SLOTS=0`.
pub(crate) fn short_read_gate() -> Option<&'static tokio::sync::Semaphore> {
    static GATE: OnceLock<Option<tokio::sync::Semaphore>> = OnceLock::new();
    GATE.get_or_init(|| {
        let default = crate::available_cpus().max(4);
        let permits = std::env::var("NAMIDB_SHORT_READ_SLOTS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(default);
        (permits > 0).then(|| tokio::sync::Semaphore::new(permits))
    })
    .as_ref()
}

/// True when every leaf of `plan` is a lookup by id or by an indexed
/// property (at least one), and every operator is a read operator that
/// works from those rows: expansions of any length (shortest paths
/// included), filters, projections, aggregation, top-N, distinct, unions,
/// joins and correlated subqueries whose own leaves are lookups or the
/// outer row. Scans, `UNWIND`, procedures, vector search, counts from
/// statistics and writes are not anchored reads.
pub(crate) fn plan_is_anchored_read(plan: &LogicalPlan) -> bool {
    let mut lookups = 0usize;
    anchored(plan, &mut lookups) && lookups > 0
}

fn anchored(plan: &LogicalPlan, lookups: &mut usize) -> bool {
    match plan {
        LogicalPlan::Empty | LogicalPlan::Argument { .. } => true,
        LogicalPlan::NodeById { input, .. }
        | LogicalPlan::NodeByPropertyValue { input, .. }
        | LogicalPlan::NodeByPropertyTuple { input, .. } => {
            *lookups += 1;
            anchored(input, lookups)
        }
        LogicalPlan::Expand { .. }
        | LogicalPlan::Filter { .. }
        | LogicalPlan::Project { .. }
        | LogicalPlan::Aggregate { .. }
        | LogicalPlan::TopN { .. }
        | LogicalPlan::Distinct { .. }
        | LogicalPlan::Union { .. }
        | LogicalPlan::CrossProduct { .. }
        | LogicalPlan::HashJoin { .. }
        | LogicalPlan::HashSemiJoin { .. }
        | LogicalPlan::SemiApply { .. }
        | LogicalPlan::Apply { .. }
        | LogicalPlan::PatternList { .. } => plan
            .children()
            .into_iter()
            .all(|child| anchored(child, lookups)),
        _ => false,
    }
}

/// Learning state of one statement.
#[derive(Debug, Default)]
struct Entry {
    /// Consecutive executions within the budget.
    streak: u32,
    /// Executions of this statement running on the lane now.
    on_lane: u32,
    /// When the oldest of those may have started (kept until none runs, so
    /// it can only overstate how long one has been running).
    lane_since: Option<Instant>,
}

impl Entry {
    fn eligible(&self, budget: Duration) -> bool {
        if self.streak < STREAK {
            return false;
        }
        // A lane run of this statement already past the budget: stop
        // admitting more of it before that run even finishes.
        !(self.on_lane > 0 && self.lane_since.is_some_and(|t| t.elapsed() > budget))
    }
}

fn table() -> &'static Mutex<HashMap<u64, Entry>> {
    static TABLE: OnceLock<Mutex<HashMap<u64, Entry>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lock() -> std::sync::MutexGuard<'static, HashMap<u64, Entry>> {
    table()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The key a statement's learning state is kept under: a hash of its text
/// (the plan cache's key; parameters are not part of it).
pub fn statement_key(query: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    query.hash(&mut hasher);
    hasher.finish()
}

/// A candidate read's handle on its learning state, created at admission.
/// Dropping it (the read ended, however it ended) records how long the read
/// held its slot.
#[derive(Debug)]
pub(crate) struct Ticket {
    key: u64,
    /// When the read was admitted; a read that never was records nothing.
    admitted: Option<Instant>,
    on_lane: bool,
}

impl Ticket {
    /// A ticket for `plan` under `key`, or `None` when the read is not a
    /// candidate (not an anchored read, or the lane is off).
    pub(crate) fn for_plan(plan: &LogicalPlan, key: Option<u64>) -> Option<Self> {
        let key = key?;
        short_read_gate()?;
        if !plan_is_anchored_read(plan) {
            return None;
        }
        Some(Self {
            key,
            admitted: None,
            on_lane: false,
        })
    }

    /// Whether this statement may take the lane now.
    pub(crate) fn eligible(&self) -> bool {
        lock()
            .get(&self.key)
            .is_some_and(|entry| entry.eligible(budget()))
    }

    /// The read was admitted (on the lane when `on_lane`): its execution
    /// time is counted from now.
    pub(crate) fn admitted(&mut self, on_lane: bool) {
        let now = Instant::now();
        self.admitted = Some(now);
        if on_lane {
            self.on_lane = true;
            SHORT_READS_ON_LANE.fetch_add(1, Ordering::Relaxed);
            let mut table = lock();
            let entry = table.entry(self.key).or_default();
            if entry.on_lane == 0 {
                entry.lane_since = Some(now);
            }
            entry.on_lane += 1;
        }
    }
}

impl Ticket {
    /// The admission was given back unused (rW67-4): undo the lane count
    /// and learn nothing from it.
    pub(crate) fn returned_unused(mut self) {
        self.admitted = None;
        if self.on_lane {
            let mut table = lock();
            if let Some(entry) = table.get_mut(&self.key) {
                entry.on_lane = entry.on_lane.saturating_sub(1);
                if entry.on_lane == 0 {
                    entry.lane_since = None;
                }
            }
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let Some(admitted) = self.admitted else {
            return;
        };
        let short = admitted.elapsed() <= budget();
        let mut table = lock();
        if table.len() >= MAX_ENTRIES && !table.contains_key(&self.key) {
            // Entries of reads still on the lane are kept, so their
            // counts stay right.
            table.retain(|_, entry| entry.on_lane > 0);
        }
        let entry = table.entry(self.key).or_default();
        entry.streak = if short {
            entry.streak.saturating_add(1)
        } else {
            0
        };
        if self.on_lane {
            entry.on_lane = entry.on_lane.saturating_sub(1);
            if entry.on_lane == 0 {
                entry.lane_since = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(query: &str) -> LogicalPlan {
        let parsed = namidb_query::parse(query).unwrap();
        namidb_query::plan(&parsed, &namidb_query::StatsCatalog::empty()).unwrap()
    }

    #[test]
    fn lookup_anchored_reads_are_candidates() {
        for query in [
            "MATCH (n) WHERE id(n) = $id MATCH (n)-[:R*0..]->(p) RETURN p.x AS x",
            "MATCH (n) WHERE id(n) = $id OPTIONAL MATCH (n)-[:R]->(m)-[:S]-(o) \
             RETURN m.x AS x, o.y AS y",
            "MATCH (a), (b) WHERE id(a) = $a AND id(b) = $b \
             MATCH p = shortestPath((a)-[:KNOWS*]-(b)) RETURN length(p) AS l",
            "MATCH (n) WHERE id(n) = $id MATCH (n)-[:KNOWS*1..2]-(f) RETURN f.name AS name",
            "MATCH (n) WHERE id(n) = $id RETURN n.name AS name",
        ] {
            assert!(
                plan_is_anchored_read(&plan(query)),
                "{query} should be an anchored read"
            );
        }
    }

    #[test]
    fn scans_unwinds_and_writes_are_not_candidates() {
        for query in [
            "MATCH (n) RETURN n",
            "MATCH (n:Person) RETURN count(n) AS c",
            "MATCH (n) WHERE id(n) = $id MATCH (m:Person) RETURN m.name AS name",
            "UNWIND $ids AS i MATCH (n) WHERE id(n) = i RETURN n.name AS name",
            "RETURN 1",
            "MATCH (n) WHERE id(n) = $id SET n.x = 1",
        ] {
            assert!(
                !plan_is_anchored_read(&plan(query)),
                "{query} must not be an anchored read"
            );
        }
    }

    #[test]
    fn a_statement_earns_the_lane_and_loses_it_on_one_slow_run() {
        let key = statement_key("short-reads-test-statement-1");
        let ran = |took: Duration| Ticket {
            key,
            admitted: Some(Instant::now() - took),
            on_lane: false,
        };
        let probe = || Ticket {
            key,
            admitted: None,
            on_lane: false,
        };
        for _ in 0..STREAK - 1 {
            drop(ran(Duration::ZERO));
            assert!(!probe().eligible());
        }
        // A read that was never admitted records nothing.
        drop(probe());
        assert!(!probe().eligible());
        drop(ran(Duration::ZERO));
        assert!(probe().eligible());
        // One run over the budget resets the streak.
        drop(ran(budget() + Duration::from_millis(1)));
        assert!(!probe().eligible());
    }

    #[test]
    fn a_lane_run_past_the_budget_blocks_the_statement_while_it_runs() {
        let key = statement_key("short-reads-test-statement-2");
        for _ in 0..STREAK {
            drop(Ticket {
                key,
                admitted: Some(Instant::now()),
                on_lane: false,
            });
        }
        let mut running = Ticket {
            key,
            admitted: None,
            on_lane: false,
        };
        running.admitted(true);
        let probe = Ticket {
            key,
            admitted: None,
            on_lane: false,
        };
        assert!(probe.eligible(), "a fresh lane run does not block");
        // Pretend the lane run started long ago.
        lock().get_mut(&key).unwrap().lane_since =
            Some(Instant::now() - budget() - Duration::from_millis(1));
        assert!(!probe.eligible(), "a lane run past the budget blocks");
        running.admitted = Some(Instant::now() - budget() - Duration::from_millis(1));
        drop(running);
        let entry_streak = lock().get(&key).unwrap().streak;
        assert_eq!(entry_streak, 0, "the slow lane run reset the streak");
        assert_eq!(lock().get(&key).unwrap().on_lane, 0);
    }
}

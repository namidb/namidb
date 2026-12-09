//! Exact `shortestPath` / `allShortestPaths` with a lower bound of 2 or more.
//!
//! Such a search needs walks longer than the shortest (`-[*2..6]-` between
//! adjacent nodes goes out and comes back another way), so it cannot keep one
//! visit per node. It keeps a few walks per `(node, hop)` state instead and
//! drops the other arrivals. That is lossless unless a kept walk is blocked
//! by its own trail (relationship uniqueness) where a dropped walk would not
//! have been: then a state the exhaustive search reaches can be missed, and
//! the search returns a longer path than the shortest, or none.
//!
//! [`KeyedLevels`] detects exactly when that can happen. A walk is *flagged*
//! once a state on its way had more arrivals than it kept (or had one of its
//! arrivals blocked, see below); an unflagged walk is the only walk that ever
//! reached each of its states, so nothing was dropped in its favour. Then:
//!
//! - a trail block on an unflagged walk is lossless: every walk the
//!   exhaustive search has at that state is this one;
//! - a trail block on a flagged walk is lossless when the blocked state is
//!   reached anyway at that level (its kept walks become flagged, so a later
//!   block on their way is checked in turn), or when every arrival at the
//!   walk's tail came over the blocked relationship (each walk there holds
//!   it, so none can take it again);
//! - any other block makes the level *lossy*.
//!
//! By induction along any trail of the exhaustive search, a search with no
//! lossy level reaches every `(node, hop)` state the exhaustive search
//! reaches (and only those), so the first level that reaches a target is its
//! shortest length. A lossy level makes the caller repeat the search keeping
//! more walks per state, and then exhaustively, within the statement's
//! deadline and memory limit.
//!
//! Every node of the start's component is reached at its breadth-first
//! distance (a shortest walk is a path, which no trail rule blocks), so a
//! level that reaches no node unseen before means every reachable node has
//! been seen: targets still unseen then have no path, and the search stops
//! instead of walking on to its upper bound (64 hops when it has none).
//!
//! `allShortestPaths` with such a bound first finds each target's shortest
//! length this way, then enumerates every trail of that length exhaustively
//! with the length as its upper bound: a target that cannot be reached is
//! answered without enumerating walks up to the 64-hop cap.
//!
//! `NAMIDB_SHORTEST_EXACT_LOWER_BOUND=0` restores the 3.6 search (one walk
//! per state, no detection; `allShortestPaths` enumerates up to the bound).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use namidb_core::id::NodeId;

use super::EdgeIdentity;

thread_local! {
    static TEST_SWITCH: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Override the switch on the CURRENT thread (`None` restores the process
/// setting). For differential tests.
pub fn set_switch_for_tests(on: Option<bool>) {
    TEST_SWITCH.with(|cell| cell.set(on));
}

/// Whether a shortest-path search with a lower bound of 2 or more is exact
/// (`NAMIDB_SHORTEST_EXACT_LOWER_BOUND`, on by default).
pub(crate) fn enabled() -> bool {
    static PROCESS: OnceLock<bool> = OnceLock::new();
    TEST_SWITCH.with(Cell::get).unwrap_or_else(|| {
        *PROCESS.get_or_init(|| {
            std::env::var("NAMIDB_SHORTEST_EXACT_LOWER_BOUND")
                .map(|raw| {
                    !matches!(
                        raw.trim().to_ascii_lowercase().as_str(),
                        "0" | "false" | "off" | "no"
                    )
                })
                .unwrap_or(true)
        })
    })
}

/// Walks kept per `(node, hop)` by the first three attempts; the fourth
/// keeps every walk.
pub(crate) const FIRST_CAP: u32 = 1;
const CAPS: [u32; 3] = [FIRST_CAP, 8, 64];

static LOSSY: AtomicU64 = AtomicU64::new(0);
static EXHAUSTIVE: AtomicU64 = AtomicU64::new(0);

/// Searches repeated because a level was lossy (for tests).
pub fn lossy_repeats() -> u64 {
    LOSSY.load(Ordering::Relaxed)
}

/// Searches that fell back to keeping every walk (for tests).
pub fn exhaustive_repeats() -> u64 {
    EXHAUSTIVE.load(Ordering::Relaxed)
}

/// The next attempt after a lossy level: more walks per state, or `None`
/// for the exhaustive search.
pub(crate) fn escalate(cap: u32, start: NodeId) -> Option<KeyedLevels> {
    LOSSY.fetch_add(1, Ordering::Relaxed);
    match CAPS.iter().find(|next| **next > cap) {
        Some(next) => Some(KeyedLevels::new(*next, start)),
        None => {
            EXHAUSTIVE.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

#[derive(Default)]
struct Arrivals {
    kept: u32,
    dropped: bool,
    /// The one relationship every arrival so far came over; `None` with
    /// `mixed` once two differ.
    edge: Option<EdgeIdentity>,
    mixed: bool,
}

impl Arrivals {
    fn note(&mut self, edge: &EdgeIdentity) {
        if self.mixed {
            return;
        }
        match &self.edge {
            None => self.edge = Some(edge.clone()),
            Some(seen) if seen == edge => {}
            Some(_) => {
                self.mixed = true;
                self.edge = None;
            }
        }
    }

    fn only_over(&self, edge: &EdgeIdentity) -> bool {
        !self.mixed && self.edge.as_ref() == Some(edge)
    }
}

/// The `(node, hop)`-keyed frontier's bookkeeping, one level at a time (see
/// the module documentation).
pub(crate) struct KeyedLevels {
    cap: u32,
    current: HashMap<NodeId, Arrivals>,
    previous: HashMap<NodeId, Arrivals>,
    blocked: HashSet<NodeId>,
    flagged: HashSet<NodeId>,
    /// Every node reached so far, at any level.
    seen: HashSet<NodeId>,
    grew: bool,
}

impl KeyedLevels {
    /// `start` counts as seen: the distance argument covers every other
    /// node, not the start's own return (a cycle back to it can be longer
    /// than every distance).
    pub(crate) fn new(cap: u32, start: NodeId) -> Self {
        Self {
            cap: cap.max(1),
            current: HashMap::new(),
            previous: HashMap::new(),
            blocked: HashSet::new(),
            flagged: HashSet::new(),
            seen: HashSet::from([start]),
            grew: false,
        }
    }

    pub(crate) fn cap(&self) -> u32 {
        self.cap
    }

    /// An arrival at `node` over `edge` that the trail rule allowed: whether
    /// the frontier keeps it.
    pub(crate) fn arrive(&mut self, node: NodeId, edge: &EdgeIdentity) -> bool {
        if self.seen.insert(node) {
            self.grew = true;
        }
        let arrivals = self.current.entry(node).or_default();
        arrivals.note(edge);
        if arrivals.kept < self.cap {
            arrivals.kept += 1;
            true
        } else {
            arrivals.dropped = true;
            false
        }
    }

    /// The walk ending at `tail` (`flagged` as carried on it) may not take
    /// `edge` to `node`: it already holds it.
    pub(crate) fn blocked(
        &mut self,
        flagged: bool,
        tail: NodeId,
        node: NodeId,
        edge: &EdgeIdentity,
    ) {
        if !flagged {
            return;
        }
        if self
            .previous
            .get(&tail)
            .is_some_and(|arrivals| arrivals.only_over(edge))
        {
            return;
        }
        self.blocked.insert(node);
        self.current.entry(node).or_default().note(edge);
    }

    /// Whether the level just sealed reached no node unseen before while
    /// none of `targets` was ever reached: then none of them has a path.
    pub(crate) fn unreachable<'t>(&self, mut targets: impl Iterator<Item = &'t NodeId>) -> bool {
        !self.grew && targets.all(|target| !self.seen.contains(target))
    }

    /// Close the level: `false` when it was lossy. Otherwise the nodes whose
    /// kept walks become flagged are answered by [`Self::flags`] until the
    /// next seal, and [`Self::unreachable`] answers for this level.
    pub(crate) fn seal(&mut self) -> bool {
        let exact = self.blocked.iter().all(|node| {
            self.current
                .get(node)
                .is_some_and(|arrivals| arrivals.kept > 0)
        });
        self.flagged.clear();
        self.flagged.extend(
            self.current
                .iter()
                .filter(|(_, arrivals)| arrivals.dropped)
                .map(|(node, _)| *node),
        );
        self.flagged.extend(self.blocked.drain());
        self.previous = std::mem::take(&mut self.current);
        exact
    }

    /// Start the next level's growth check (after [`Self::unreachable`]).
    pub(crate) fn next_level(&mut self) {
        self.grew = false;
    }

    /// Whether the walks kept at `node` on the level just sealed are flagged.
    pub(crate) fn flags(&self, node: NodeId) -> bool {
        self.flagged.contains(&node)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u128) -> NodeId {
        NodeId::from_uuid(uuid::Uuid::from_u128(n))
    }

    fn edge(n: u32) -> EdgeIdentity {
        ("R".to_string(), id(1), id(2), n)
    }

    #[test]
    fn a_block_on_an_unflagged_walk_is_lossless() {
        let mut levels = KeyedLevels::new(1, id(99));
        let (a, b) = (id(10), id(11));
        assert!(levels.arrive(a, &edge(1)));
        assert!(levels.seal());
        levels.blocked(false, a, b, &edge(1));
        assert!(levels.seal());
    }

    #[test]
    fn an_unresolved_block_on_a_flagged_walk_is_lossy() {
        let mut levels = KeyedLevels::new(1, id(99));
        let (a, b) = (id(10), id(11));
        assert!(levels.arrive(a, &edge(1)));
        assert!(!levels.arrive(a, &edge(2)));
        assert!(levels.seal());
        assert!(levels.flags(a));
        // The kept walk came over 1; the dropped one over 2 could take 1.
        levels.blocked(true, a, b, &edge(1));
        assert!(!levels.seal());
    }

    #[test]
    fn a_block_resolved_by_another_arrival_flags_it() {
        let mut levels = KeyedLevels::new(1, id(99));
        let (a, b) = (id(10), id(11));
        assert!(levels.arrive(a, &edge(1)));
        assert!(!levels.arrive(a, &edge(2)));
        assert!(levels.seal());
        levels.blocked(true, a, b, &edge(1));
        assert!(levels.arrive(b, &edge(3)));
        assert!(levels.seal());
        assert!(levels.flags(b));
    }

    #[test]
    fn a_block_over_the_only_way_in_is_lossless() {
        let mut levels = KeyedLevels::new(1, id(99));
        let (a, b) = (id(10), id(11));
        assert!(levels.arrive(a, &edge(1)));
        assert!(!levels.arrive(a, &edge(1)));
        assert!(levels.seal());
        levels.blocked(true, a, b, &edge(1));
        assert!(levels.seal());
    }
}

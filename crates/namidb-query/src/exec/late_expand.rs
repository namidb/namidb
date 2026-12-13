//! Late work under a top-k over expansions (3.7).
//!
//! Two routes, each with its own switch:
//!
//! 1. **The cut reaches every chunk** (`NAMIDB_LATE_EXPAND_TOPN`). A
//!    streamed top-k (`exec::stream_pipe::try_streamed_topn`) whose keys
//!    read the outermost Expand's endpoint by property hands the read a
//!    running cut (`exec::endpoint_prefilter::TopKCut`): an endpoint whose
//!    keys cannot enter the full heap is refused on its typed cells, before
//!    any value is built. The Expand resolved the endpoints of all its input
//!    rows before the first row reached the heap, so the cut was still
//!    empty when every endpoint was read and bound, and every one was. Here
//!    the rows enter that Expand in growing chunks ([`CutChunks`]): the
//!    heap fills on the first chunk, and every later chunk is read with the
//!    cut its predecessors tightened, so only the endpoints that can still
//!    enter are bound. An Expand emits the rows of each input row together
//!    and in input order, so the chunks' outputs, concatenated, are the
//!    unchunked output in its order, and the heap (ties broken by that
//!    position) keeps the same window.
//!
//! 2. **A top-k below a trailing Expand** (`NAMIDB_TOPN_BELOW_EXPAND`, plan
//!    rule `optimize::topn_below_expand`). `... -[:R]->(b) RETURN ... ORDER
//!    BY <keys of rows before the hop> LIMIT k` expanded every input row and
//!    then kept `k` rows. The keys do not read the hop, so every row an
//!    input row expands into has that input row's keys, and the plain
//!    order of the expanded rows (keys, then position) is the order of
//!    (keys and position of the input row, then the hop's own order). Here
//!    the input rows are ranked first (a top-k of the input, itself served
//!    by the streamed and late-binding routes), then expanded in that order
//!    until `skip + limit` rows are produced: what comes after can only
//!    sort after them. When the ranked inputs run out before that (inputs
//!    that expand into no row), the input is ranked once more, as deep as
//!    the rows they gave suggest; when that is far past the window, or on
//!    a second shortfall, the plain path answers (it expands every input
//!    row), so a hop that keeps few of its inputs costs at most two
//!    rankings more than before.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::OnceLock;

use namidb_storage::Snapshot;

use super::expr::Params;
use super::row::Row;
use super::walker::{
    carry_retain, execute_expand_projected_into, should_skip_target_materialize, ExecError,
    PlanRouting,
};
use crate::optimize::topn_below_expand::TrailingExpand;
use crate::plan::logical::OrderKey;

/// `0` / `off` / `false` sends every input row through the outermost
/// Expand of a streamed top-k at once (route 1 off).
pub const LATE_EXPAND_TOPN_ENV: &str = "NAMIDB_LATE_EXPAND_TOPN";

thread_local! {
    static CHUNKS_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

fn env_on(name: &str) -> bool {
    !matches!(
        std::env::var(name)
            .ok()
            .map(|raw| raw.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether route 1 is on for this thread.
pub fn cut_chunks_enabled() -> bool {
    if let Some(forced) = CHUNKS_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_on(LATE_EXPAND_TOPN_ENV))
}

/// Force route 1 on or off for the calling thread (`None` restores the
/// process setting), for differential tests.
pub fn set_cut_chunks_for_tests(enabled: Option<bool>) {
    CHUNKS_OVERRIDE.with(|cell| cell.set(enabled));
}

static CHUNKED_RUNS: AtomicU64 = AtomicU64::new(0);
static BELOW_EXPAND_RUNS: AtomicU64 = AtomicU64::new(0);
static BELOW_EXPAND_RERANKS: AtomicU64 = AtomicU64::new(0);

/// `(top-k Expands fed in chunks, top-ks run below a trailing Expand, of
/// those the input rankings repeated deeper)` since the process started,
/// for route tests.
pub fn late_expand_counts() -> (u64, u64, u64) {
    (
        CHUNKED_RUNS.load(AtomicOrdering::Relaxed),
        BELOW_EXPAND_RUNS.load(AtomicOrdering::Relaxed),
        BELOW_EXPAND_RERANKS.load(AtomicOrdering::Relaxed),
    )
}

/// Input rows of the first chunk: enough, on most graphs, to fill a heap
/// of a few dozen rows, so the cut is set from the second chunk on.
const FIRST_CUT_CHUNK: usize = 4;
/// Chunks double up to this many input rows.
const MAX_CUT_CHUNK: usize = 1_024;

/// The input rows of a top-k's outermost Expand, in order, cut into
/// chunks that double from [`FIRST_CUT_CHUNK`] to [`MAX_CUT_CHUNK`] rows
/// (one chunk of everything when route 1 does not apply).
pub(crate) struct CutChunks {
    rest: std::vec::IntoIter<Row>,
    next: usize,
}

impl CutChunks {
    /// `with_cut`: whether the top-k hands the Expand's read a cut.
    pub(crate) fn new(rows: Vec<Row>, with_cut: bool) -> Self {
        let next = if with_cut && rows.len() > FIRST_CUT_CHUNK && cut_chunks_enabled() {
            CHUNKED_RUNS.fetch_add(1, AtomicOrdering::Relaxed);
            FIRST_CUT_CHUNK
        } else {
            usize::MAX
        };
        Self {
            rest: rows.into_iter(),
            next,
        }
    }

    /// The next chunk, `None` once every row was handed out. The first
    /// chunk of an empty input is empty (the Expand still runs once).
    pub(crate) fn next_chunk(&mut self, first: bool) -> Option<Vec<Row>> {
        if !first && self.rest.len() == 0 {
            return None;
        }
        let size = self.next;
        self.next = size.saturating_mul(2).min(MAX_CUT_CHUNK.max(size));
        if size == usize::MAX {
            return Some(self.rest.by_ref().collect());
        }
        Some(self.rest.by_ref().take(size).collect())
    }
}

/// `TopN { keys, skip, limit }` over the trailing Expand `hop` (see the
/// module documentation, route 2), or `None` when the switch is off or the
/// window is empty. Returns the window, SKIP applied.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn try_topn_below_expand(
    hop: &TrailingExpand<'_>,
    keys: &[OrderKey],
    skip: usize,
    limit: usize,
    snapshot: &Snapshot<'_>,
    params: &Params,
    outer: Option<&Row>,
    routing: &PlanRouting,
) -> Result<Option<Vec<Row>>, ExecError> {
    if !crate::optimize::topn_below_expand::enabled() {
        return Ok(None);
    }
    let bound = skip.saturating_add(limit);
    if bound == 0 || bound == usize::MAX {
        return Ok(None);
    }
    BELOW_EXPAND_RUNS.fetch_add(1, AtomicOrdering::Relaxed);
    let mut depth = bound;
    let mut tries = 0usize;
    loop {
        crate::exec::limits::check_deadline()?;
        // The best `depth` input rows in the plain order of their keys
        // (ties by position).
        let ranked = super::walker::execute_topn_window(
            hop.input,
            keys,
            0,
            depth as u64,
            snapshot,
            params,
            outer,
            routing,
        )
        .await?;
        let exhausted = ranked.len() < depth;
        let produced = expand_ranked(hop, ranked, bound, snapshot, routing).await?;
        if produced.len() >= bound || exhausted {
            return Ok(Some(produced.into_iter().skip(skip).take(limit).collect()));
        }
        // Too few rows: the ranked inputs expand into fewer rows than the
        // window. Rank once more, as deep as the rows they gave suggest;
        // when that is far past the window, or on a second shortfall, the
        // plain path answers (it expands every input row).
        BELOW_EXPAND_RERANKS.fetch_add(1, AtomicOrdering::Relaxed);
        tries += 1;
        let estimate = depth
            .saturating_mul(bound.saturating_mul(2))
            .checked_div(produced.len())
            .unwrap_or(usize::MAX);
        if tries >= 2 || estimate > bound.saturating_mul(64) {
            return Ok(None);
        }
        depth = estimate.max(depth.saturating_mul(2));
    }
}

/// Expand the ranked input rows in their order, in chunks that grow from
/// `bound` rows, until `bound` rows are produced; returns the rows
/// produced (at least the first `bound` of the plain order, when there are
/// that many).
async fn expand_ranked(
    hop: &TrailingExpand<'_>,
    ranked: Vec<Row>,
    bound: usize,
    snapshot: &Snapshot<'_>,
    routing: &PlanRouting,
) -> Result<Vec<Row>, ExecError> {
    let mut ranked = ranked;
    // The bindings nothing above reads are dropped, as the plain Expand
    // drops them from its input.
    if let Some(keep) = routing.carry_keep(hop.plan) {
        for row in &mut ranked {
            carry_retain(row, Some(keep));
        }
    }
    let skip_materialize =
        should_skip_target_materialize(routing, hop.target_alias, None, None, false);
    let projection = routing.target_projection(hop.target_alias, None);
    let mut out: Vec<Row> = Vec::new();
    let mut rest = ranked.into_iter();
    let mut chunk = bound;
    while out.len() < bound && rest.len() > 0 {
        crate::exec::limits::check_deadline()?;
        let input: Vec<Row> = rest.by_ref().take(chunk).collect();
        let produced = execute_expand_projected_into(
            input,
            hop.source,
            hop.edge_type,
            hop.direction,
            hop.rel_alias,
            hop.target_alias,
            hop.target_labels,
            None,
            hop.optional,
            false,
            crate::plan::ShortestMode::None,
            None,
            hop.unique_rels,
            snapshot,
            routing.edge_read_mode(hop.rel_alias, None),
            skip_materialize,
            None,
            false,
            projection,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .await?;
        out.extend(produced);
        crate::exec::limits::check_row_cap(out.len().min(bound))?;
        chunk = chunk.saturating_mul(2);
    }
    Ok(out)
}

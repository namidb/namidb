//! Late work under a top-k over expansions (3.7).
//!
//! **The cut reaches every chunk** (`NAMIDB_LATE_EXPAND_TOPN`). A streamed
//! top-k (`exec::stream_pipe::try_streamed_topn`) whose keys read the
//! outermost Expand's endpoint by property hands the read a running cut
//! (`exec::endpoint_prefilter::TopKCut`): an endpoint whose keys cannot
//! enter the full heap is refused on its typed cells, before any value is
//! built. The Expand resolved the endpoints of all its input rows before
//! the first row reached the heap, so the cut was still empty when every
//! endpoint was read and bound, and every one was. Here the rows enter that
//! Expand in growing chunks ([`CutChunks`]): the heap fills on the first
//! chunk, and every later chunk is read with the cut its predecessors
//! tightened, so only the endpoints that can still enter are bound. An
//! Expand emits the rows of each input row together and in input order, so
//! the chunks' outputs, concatenated, are the unchunked output in its
//! order, and the heap (ties broken by that position) keeps the same
//! window.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::OnceLock;

use super::row::Row;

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

/// Top-k Expands fed in chunks since the process started, for route tests.
pub fn chunked_runs() -> u64 {
    CHUNKED_RUNS.load(AtomicOrdering::Relaxed)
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

//! 3.6 cf-edges: which edge types an uncommitted batch holds parallel
//! relationship rows of, and how its rewritten parallel bytes are capped.
//!
//! * The types a commit flags (and whose `parallel_edge_meta.last_seq` it
//!   advances) are the types whose *final* staged row of some pair is in the
//!   reserved representation, read from the batch's last-write-wins fold
//!   (PE-6: a pair made parallel and then deleted in the same batch flags
//!   nothing). After a commit the rows still staged (behind a seal) keep
//!   their types pending even when the manifest already flags them (PE-1):
//!   their own commit advances `last_seq`, and re-flags a type a compaction
//!   unflagged meanwhile.
//!   `NAMIDB_PARALLEL_TYPES_FROM_FOLD=0` restores the earlier set (the
//!   pending set as staged, dropped once the manifest flags a type).
//! * The rewritten-bytes cap `NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES` is
//!   charged per request (PE-5): a group-commit batch spans many requests,
//!   and one request must not fail for the bytes another one staged. The
//!   whole batch keeps a larger memory guard
//!   (`NAMIDB_PARALLEL_EDGES_MAX_BATCH_STAGED_BYTES`, default twice the
//!   request cap) that fails with the retryable `StagingBacklog`.
//!   `NAMIDB_PARALLEL_EDGES_STAGED_PER_REQUEST=0` restores the batch-wide
//!   precondition.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};

use super::WriterSession;
use crate::error::{Error, Result};
use crate::flush::EdgeWriteRecord;
use crate::memtable::MemOp;

/// `NAMIDB_PARALLEL_TYPES_FROM_FOLD` (default on).
pub const PARALLEL_TYPES_FROM_FOLD_ENV: &str = "NAMIDB_PARALLEL_TYPES_FROM_FOLD";
/// `NAMIDB_PARALLEL_EDGES_STAGED_PER_REQUEST` (default on).
pub const PARALLEL_STAGED_PER_REQUEST_ENV: &str = "NAMIDB_PARALLEL_EDGES_STAGED_PER_REQUEST";
/// `NAMIDB_PARALLEL_EDGES_MAX_BATCH_STAGED_BYTES` (default 2x the request cap).
pub const PARALLEL_MAX_BATCH_STAGED_BYTES_ENV: &str =
    "NAMIDB_PARALLEL_EDGES_MAX_BATCH_STAGED_BYTES";

static BATCH_GUARD_REFUSALS: AtomicU64 = AtomicU64::new(0);
static TYPES_KEPT_AFTER_SEAL: AtomicU64 = AtomicU64::new(0);

/// `(requests refused by the batch-wide parallel-bytes guard, parallel types
/// kept pending after a commit because rows staged behind it hold them)`.
pub fn parallel_staging_stats() -> (u64, u64) {
    (
        BATCH_GUARD_REFUSALS.load(Ordering::Relaxed),
        TYPES_KEPT_AFTER_SEAL.load(Ordering::Relaxed),
    )
}

pub(super) fn from_fold() -> bool {
    !crate::background::env_flag_off(PARALLEL_TYPES_FROM_FOLD_ENV)
}

fn per_request() -> bool {
    !crate::background::env_flag_off(PARALLEL_STAGED_PER_REQUEST_ENV)
}

fn batch_cap(request_cap: usize) -> usize {
    std::env::var(PARALLEL_MAX_BATCH_STAGED_BYTES_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|cap| *cap >= 1)
        .unwrap_or_else(|| request_cap.saturating_mul(2))
        .max(request_cap)
}

impl WriterSession {
    /// Edge types whose final staged row of some pair (or a changed row an
    /// open scope still holds) is a parallel row. Candidates are the pending
    /// types: every path that stages a parallel row adds its type there
    /// (`put_edge_row_payload`, a scope's create, a fork's apply), and only
    /// this recount removes one, so a plain write burst on a flagged type
    /// costs no scan.
    pub(super) fn staged_parallel_types(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for edge_type in &self.pending_parallel_types {
            for (_, entry) in self.staged_memtable.iter_edge_type(edge_type) {
                let MemOp::Upsert(payload) = &entry.op else {
                    continue;
                };
                if !crate::parallel_meta::may_hold_reserved(payload) {
                    continue;
                }
                // A payload that does not decode keeps its type flagged:
                // over-flagging is safe, under-flagging is not.
                let parallel = EdgeWriteRecord::decode(payload).map_or(true, |record| {
                    crate::parallel_edges::is_parallel_properties(&record.properties)
                });
                if parallel {
                    out.insert(edge_type.clone());
                    break;
                }
            }
        }
        for edge_type in self.dirty_parallel_row_types() {
            out.insert(edge_type);
        }
        out
    }

    /// The types the commit of the whole staged batch flags.
    pub(super) fn commit_parallel_types(&self) -> BTreeSet<String> {
        if from_fold() {
            self.staged_parallel_types()
        } else {
            self.pending_parallel_types.clone()
        }
    }

    /// After a commit installed: the pending types are those of the rows
    /// still staged (behind the seal), committed-flagged types included.
    pub(super) fn retype_after_commit(&mut self) {
        if from_fold() {
            if self.pending_payloads.is_empty() && !self.has_unstaged_edge_rows() {
                self.pending_parallel_types.clear();
                return;
            }
            let types = self.staged_parallel_types();
            let manifest = &self.current.manifest;
            let kept = types
                .iter()
                .filter(|edge_type| manifest.has_parallel_edges(edge_type))
                .count();
            TYPES_KEPT_AFTER_SEAL.fetch_add(kept as u64, Ordering::Relaxed);
            self.pending_parallel_types = types;
        } else {
            let manifest = &self.current.manifest;
            self.pending_parallel_types
                .retain(|edge_type| !manifest.has_parallel_edges(edge_type));
        }
    }

    /// Whether `bytes` more rewritten parallel-row bytes may be staged for
    /// `edge_type` (see the module docs).
    pub(super) fn admit_parallel_bytes(&self, edge_type: &str, bytes: usize) -> Result<()> {
        let request_cap = crate::parallel_edges::max_staged_bytes();
        let blamed = if per_request() {
            self.request_parallel_bytes.saturating_add(bytes)
        } else {
            self.pending_parallel_bytes.saturating_add(bytes)
        };
        if blamed > request_cap {
            return Err(Error::precondition(format!(
                "this transaction rewrote {blamed} bytes of parallel `{edge_type}` \
                 relationship rows, over NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES=\
                 {request_cap}; split it into smaller transactions"
            )));
        }
        if per_request() {
            let cap = batch_cap(request_cap);
            let staged = self.pending_parallel_bytes.saturating_add(bytes);
            if staged > cap {
                BATCH_GUARD_REFUSALS.fetch_add(1, Ordering::Relaxed);
                return Err(Error::StagingBacklog {
                    staged_bytes: self.pending_parallel_bytes,
                    cap_bytes: cap,
                });
            }
        }
        Ok(())
    }

    /// `bytes` of rewritten parallel rows were staged.
    pub(super) fn note_parallel_bytes(&mut self, bytes: usize) {
        self.pending_parallel_bytes = self.pending_parallel_bytes.saturating_add(bytes);
        self.request_parallel_bytes = self.request_parallel_bytes.saturating_add(bytes);
    }

    /// A request scope opened or closed, or the batch was committed,
    /// rolled back or discarded: the next request starts from zero.
    pub(super) fn reset_request_parallel_bytes(&mut self) {
        self.request_parallel_bytes = 0;
    }
}

//! Storage-engine errors.
//!
//! These are the failure modes that surface at the boundary of the
//! `namidb-storage` crate. Cross-crate consumers can decide whether to
//! retry (most CAS losses), abort (corruption), or fence (epoch mismatch).

use std::result::Result as StdResult;

use thiserror::Error;

pub type Result<T, E = Error> = StdResult<T, E>;

#[derive(Debug, Error)]
pub enum Error {
    /// The object store returned an error we did not specifically classify.
    #[error("object store error: {0}")]
    ObjectStore(#[from] object_store::Error),

    /// Path parsing failed.
    #[error("invalid object store path: {0}")]
    Path(#[from] object_store::path::Error),

    /// JSON ser/de.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Standard I/O error (used for in-memory adapters and bincode codecs).
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// We lost the manifest CAS race; another writer advanced the version.
    /// Callers should reload the manifest and retry.
    #[error("manifest commit lost CAS race; expected version {expected}, found {found}")]
    ManifestCommitCas { expected: u64, found: u64 },

    /// The pointer family could not be resolved to a definitive current version
    /// from the cached lower bound — typically the forward probe exhausted its
    /// window because the namespace advanced far past the bound while a LIST was
    /// stale. **Retryable:** the read-after-write advisory (`current.json`)
    /// catches up, so the caller should retry rather than treat it as fatal.
    #[error("manifest pointer resolution is temporarily stale; retry")]
    PointerResolveStale,

    /// A precondition we believed held was violated by the world we observed.
    #[error("precondition failed: {0}")]
    Precondition(String),

    /// A read query ran past its wall-clock deadline while this crate was
    /// decoding or merging SSTs (cooperative cancellation, see
    /// [`crate::cancel`]). The query layer maps it to its own timeout error.
    /// Only raised when a deadline is in scope.
    #[error("read query exceeded its deadline")]
    Timeout,

    /// The query was cancelled by an administrator while this crate was
    /// decoding or merging (same cooperative probes as [`Self::Timeout`],
    /// different cause — see [`crate::cancel::with_cancel_flag`]).
    #[error("query cancelled by administrator")]
    Cancelled,

    /// The query's memory account (a [`crate::cancel::MemoryHook`] scoped by
    /// the query layer) refused more memory while this crate was
    /// materialising rows for it, or the process reached its memory
    /// ceiling. The query layer maps it to its own memory-limit error with
    /// the exact figures. Only raised when a hook is in scope.
    #[error("query exceeded its memory limit while reading")]
    MemoryLimit,

    /// A valid monolithic search accelerator cannot fit inside the configured
    /// decoded-index cache pool. This is intentionally not treated as
    /// "index absent": silently selecting the exact O(corpus) fallback would
    /// hide a production sizing error and can saturate the service.
    #[error(
        "{index_kind} index at {path} requires an estimated {required_bytes} decoded bytes, \
         but the shared search-index cache pool has {capacity_bytes} bytes; raise \
         NAMIDB_SEARCH_INDEX_CACHE_MAX_BYTES and, if needed, NAMIDB_CACHE_MAX_BYTES"
    )]
    CacheCapacity {
        index_kind: &'static str,
        path: String,
        required_bytes: usize,
        capacity_bytes: usize,
    },

    /// A search can preserve its requested accuracy only with more transient
    /// workspace than the process-wide query pool permits. Concurrent searches
    /// that individually fit are queued; this error means the request itself
    /// requires a larger configured ceiling. Implementations must not silently
    /// reduce recall, `k`, or query semantics to fit.
    #[error(
        "{operation} requires {required_bytes} bytes of query workspace, but \
         NAMIDB_SEARCH_WORKSPACE_MAX_BYTES provides {capacity_bytes} bytes"
    )]
    QueryWorkspaceExceeded {
        operation: &'static str,
        required_bytes: usize,
        capacity_bytes: usize,
    },

    /// An explicitly unbounded search (`k = None`) exceeded its configured
    /// materialised-result allowance. This is an error rather than an
    /// implicit truncation so callers never mistake a partial result for the
    /// complete result set.
    #[error(
        "{index_kind} search without a finite k requires an estimated \
         {estimated_bytes} result bytes, exceeding \
         NAMIDB_SEARCH_MAX_RESULT_BYTES={limit_bytes}; pass `k` or add `LIMIT` \
         (an unbounded search may return at most {} documents), raise the \
         limit, or use a streaming result API",
        limit_bytes / crate::search_workspace::MATERIALISED_TEXT_RESULT_BYTES_PER_HIT
    )]
    SearchResultLimitExceeded {
        index_kind: &'static str,
        estimated_bytes: usize,
        limit_bytes: usize,
    },

    /// One document is too large for the exact BM25 fallback's bounded
    /// streaming workspace. The input limit is checked before tokenization, so
    /// this error is deterministic and cannot leave a partial ranking.
    #[error(
        "{operation} document contains {document_bytes} UTF-8 bytes across its \
         configured string fields, exceeding \
         NAMIDB_BM25_MAX_DOCUMENT_BYTES={limit_bytes}; raise both this limit \
         and NAMIDB_SEARCH_WORKSPACE_MAX_BYTES with matching process headroom"
    )]
    SearchDocumentLimitExceeded {
        operation: &'static str,
        document_bytes: usize,
        limit_bytes: usize,
    },

    /// A search whose cost, known before any posting is read, exceeds an
    /// opt-in bound (3.8; both are off by default): too many distinct query terms
    /// (`NAMIDB_SEARCH_TEXT_MAX_TERMS`), or more posting bytes than
    /// `NAMIDB_SEARCH_TEXT_MAX_WALK_BYTES` for a segment the window scorer
    /// must walk in full (a phrase query, or more terms than MaxScore
    /// takes). Deterministic: the same query fails the same way, so a
    /// client must change the query rather than retry it. Nothing was read
    /// or scored.
    #[error(
        "{index_kind} search is too expensive: {detail} ({measure} {value}, limit \
         {limit} set by {setting}); shorten the query or remove common words \
         (for example create the index with stopwords:true)"
    )]
    SearchQueryTooExpensive {
        index_kind: &'static str,
        /// What was measured: `"terms"` or `"posting_bytes"`.
        measure: &'static str,
        value: u64,
        limit: u64,
        /// The setting that holds `limit`.
        setting: &'static str,
        /// A human-readable reason.
        detail: String,
    },

    /// A `CREATE` would add one more relationship of `rel_type` to a pair of
    /// nodes that already has `cap` of them
    /// (`NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR`). Deterministic: the statement is
    /// rolled back and the same statement fails again. 3.6.0 reported it as
    /// a [`Self::Precondition`], which HTTP answered as an unclassified 500.
    #[error(
        "relationship limit reached: {cap} `{rel_type}` relationships already link \
         these two nodes (NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR)"
    )]
    RelationshipLimit { cap: usize, rel_type: String },

    /// A node write would take the namespace's distinct node property names
    /// past what the property pages hold (`setting`, at `limit`), or names
    /// a property the catalog cannot keep (empty, or longer than its name
    /// limit), or holds a value the property pages cannot store (a Map key
    /// past the name limit, more elements or encoded bytes than their
    /// limits). Refused before the write is staged, so every acknowledged
    /// write can be flushed and compacted (3.7.0 acknowledged such a write,
    /// then failed every flush and compaction of the namespace).
    /// Deterministic: the statement is rolled back.
    #[error("{detail} ({setting}={limit})")]
    PropertyKeyLimit {
        detail: String,
        limit: u64,
        setting: &'static str,
    },

    /// A write would store a property value that nests lists or maps deeper
    /// than the storage keeps ([`crate::flush::MAX_PROPERTY_VALUE_DEPTH`]
    /// levels). Refused before the write is staged, so every acknowledged
    /// write can be flushed and read back (3.7.0 acknowledged such a write,
    /// then could not flush it, and from about 62 levels could not read the
    /// namespace). Deterministic: the statement is rolled back.
    #[error(
        "property `{property}` nests lists or maps more than {limit} levels deep, which cannot \
         be stored"
    )]
    ValueTooDeep { property: String, limit: usize },

    /// The expected manifest version does not exist yet.
    #[error("manifest version {0} not found")]
    ManifestNotFound(u64),

    /// We were fenced: our local epoch is older than the current one in
    /// object storage. Caller should drop its writer state.
    #[error("writer fenced: local epoch {mine}, current epoch {current}")]
    Fenced { mine: u64, current: u64 },

    /// A commit whose WAL segment and manifest body both landed got an
    /// answer from the store that proves neither its success nor its
    /// failure: the write may already be durable (a peer's stall repair can
    /// publish it), or may never become so. It must be reported as
    /// indeterminate, never as a failure a client may blindly retry. The
    /// session is poisoned; reopening it resolves the version.
    #[error(
        "commit outcome indeterminate (manifest version {version}): {detail}; the write \
         may already be durable, verify before retrying"
    )]
    CommitOutcomeUnknown { version: u64, detail: String },

    /// `claim_writer` kept losing the manifest CAS to a body that already
    /// exists at `version` while the pointer never advanced to it — the
    /// signature of an orphan manifest body left by a writer that wrote
    /// the body but crashed before the pointer CAS (e.g. a transient
    /// error in `cas_pointer`). Nobody can supersede that version under
    /// `PutMode::Create`, so the namespace cannot be claimed until the
    /// orphan at `manifest/v{version}.json` is removed. Distinct from
    /// `ManifestCommitCas` (a live race that resolves on retry) so callers
    /// and operators can tell a recoverable race from a stuck namespace.
    #[error(
        "orphan manifest body blocks claim: a body exists at version {version} \
         but the pointer never advanced to it"
    )]
    OrphanManifestBody { version: u64 },

    /// The namespace was written in a storage format newer than this build
    /// supports (see [`crate::format`]). Nothing was read or written.
    #[error(
        "namespace was written in storage format {found} by {written_by} and needs \
         format {required} to {access}; this build of NamiDB supports up to format \
         {supported}. upgrade NamiDB to open it"
    )]
    NewerStorageFormat {
        found: u32,
        required: u32,
        supported: u32,
        written_by: String,
        access: &'static str,
    },

    /// The namespace holds data an older release can still read, and a writer
    /// opened with [`crate::format::FormatUpgrade::Refuse`] would make it
    /// unreadable to that release with its first write. Nothing was changed.
    #[error(
        "namespace is in storage format {found} (NamiDB 2.x); writing to it with this build \
         stores new data in format {current}, which NamiDB 2.x cannot read. open it read-only, \
         or opt in to the upgrade (Python: Client(uri, upgrade=True)) and take a backup first; \
         `namidb migrate` then rewrites the old SSTs"
    )]
    StorageFormatUpgradeRequired { found: u32, current: u32 },

    /// 3.6: `staged_bytes` are already staged behind the
    /// commit in flight (by this writer, or by every writer of the process),
    /// and staging more would pass `cap_bytes`
    /// (`NAMIDB_STAGED_DURING_COMMIT_MAX_BYTES`, or its process-wide
    /// `_TOTAL_MAX_BYTES`). The refused statement is rolled back like any
    /// failed statement; it is safe to retry once the commit in flight is
    /// done.
    #[error(
        "writer backlog: {staged_bytes} bytes are already staged behind the commit in \
         flight (cap {cap_bytes} bytes); nothing was applied, retry"
    )]
    StagingBacklog {
        staged_bytes: usize,
        cap_bytes: usize,
    },

    /// A CRC or schema check on a stored artefact failed.
    #[error("corrupted artefact at {path}: {detail}")]
    Corrupted { path: String, detail: String },

    /// The caller asked us to do something that violates the contract of the
    /// storage layer (e.g. write to a namespace it does not own).
    #[error("invariant violation: {0}")]
    Invariant(String),

    /// Bubble-up from `namidb-core`.
    #[error("core error: {0}")]
    Core(#[from] namidb_core::Error),
}

impl Error {
    pub fn invariant(msg: impl Into<String>) -> Self {
        Error::Invariant(msg.into())
    }
    pub fn precondition(msg: impl Into<String>) -> Self {
        Error::Precondition(msg.into())
    }

    /// `true` when the single-writer contract's remedy for this error is to
    /// drop the `WriterSession` and reopen the namespace rather than retry
    /// in place: the writer was fenced by a newer epoch, or it lost the
    /// manifest CAS (its view of the current version is stale for good).
    ///
    /// The third drop-and-reopen state — a session poisoned by a terminal
    /// commit failure — surfaces as [`Error::Precondition`], which is also
    /// how user-level failures (e.g. duplicate DDL) are reported, so it
    /// cannot be classified from the error alone. Callers must consult
    /// `WriterSession::is_poisoned()` alongside this method.
    pub fn requires_writer_reopen(&self) -> bool {
        matches!(
            self,
            Error::Fenced { .. }
                | Error::ManifestCommitCas { .. }
                | Error::CommitOutcomeUnknown { .. }
        )
    }

    /// `true` when a write that failed with this error may nevertheless be
    /// (or become) durable: the client must be told the outcome is unknown,
    /// with a class it does not retry automatically.
    pub fn is_commit_outcome_unknown(&self) -> bool {
        matches!(self, Error::CommitOutcomeUnknown { .. })
    }

    /// True when the failure is machine-local persistence (spool/scratch
    /// disk I/O — disk full, unwritable spool directory) rather than the
    /// object store or a logical error. A flush that fails this way will
    /// fail identically on every immediate retry: the O(corpus) build
    /// grinds the same full disk while holding the writer lock, starving
    /// every write into "writer is busy". Servers should treat it as a
    /// degrade-writes-keep-serving-reads condition and back off the retry
    /// cadence until the local condition clears.
    pub fn is_local_persistence(&self) -> bool {
        matches!(self, Error::Io(_))
    }

    /// A flush found a vector/full-text index at its delta-segment ceiling
    /// (`NAMIDB_SEARCH_LSM_MAX_SEGMENTS`). Nothing changed; a search-only
    /// compaction ([`crate::CompactionBasis::prepare_search_only`]) frees the
    /// segments, after which the same flush succeeds.
    pub fn is_search_segment_cap(&self) -> bool {
        matches!(self, Error::Precondition(message) if message.contains(SEARCH_SEGMENT_CAP_MARKER))
    }
}

/// Stable fragment of the segment-ceiling flush error that
/// [`Error::is_search_segment_cap`] recognises.
pub(crate) const SEARCH_SEGMENT_CAP_MARKER: &str = "compact it before flushing another delta";

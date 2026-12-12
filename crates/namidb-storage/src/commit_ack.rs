//! 3.8 W10: the one-round-trip commit (opt-in, `NAMIDB_COMMIT_ACK=body`).
//!
//! ## The 3.7 commit (`NAMIDB_COMMIT_ACK=pointer`, the default)
//!
//! A write statement's commit is two object-store round trips in sequence:
//! the WAL segment PUT and the manifest body PUT together, then the pointer
//! create `manifest/pointer/p<v+1>.json`. The pointer create is the
//! acknowledgement point.
//!
//! ## The body-acknowledged commit (`NAMIDB_COMMIT_ACK=body`)
//!
//! The commit is acknowledged as soon as the WAL segment and the manifest
//! body have both landed: one round trip. The pointer is created right after,
//! off the acknowledgement path (it "is owed"), and the next commit's first
//! round waits for it beside its own two PUTs, so a writer that commits back
//! to back still pays one round trip per commit.
//!
//! Why the body is a safe acknowledgement point (the writes verifier's
//! "simpler variant" of design fix J, reusing the 3.6 stall repair instead of
//! a WAL-chain probe):
//!
//! - Manifest bodies `manifest/v<N>.json` are create-only, and a pointer
//!   `p<N>` is only ever written for the body at `v<N>`, with bytes that
//!   follow from that body alone (version, epoch, path). Once this writer's
//!   body for `v+1` exists, every pointer `p<v+1>` that can ever exist names
//!   it: the body create decides who owns the version.
//! - A body whose WAL segment also landed (same xxh3) is exactly what a
//!   claim's stall repair ([`crate::manifest::ManifestStore`]'s
//!   `repair_stalled_commit`) adopts: it publishes the pointer with the same
//!   bytes. The repair deletes a body only when its WAL slot is empty (it
//!   fences the slot first), holds other bytes, or an SST it adds is
//!   missing; none of these holds for an acknowledged commit. So a writer
//!   that dies between the acknowledgement and its pointer loses nothing: the
//!   next claim publishes the pointer.
//! - A zombie writer that won the body race made its commit durable the same
//!   way and the claimant adopts it; a zombie that lost the race fails its
//!   body create and acknowledges nothing (as in 3.7).
//! - The owed pointer is never "resolved" by deleting the body and WAL (the
//!   3.7 path for a pointer create that definitely failed): it is retried,
//!   and if it still cannot land the session is poisoned and the next claim
//!   publishes it.
//!
//! Invariants that keep readers, followers and the repair simple:
//!
//! - At most ONE pointer is owed per writer, and `p<v+2>` is never created
//!   before `p<v+1>` landed (every pointer create first settles the owed
//!   one), so the pointer family stays contiguous for the forward probes.
//! - So at most two bodies are ever unpublished (`v+1` while its pointer is
//!   in flight, `v+2` while its own first round is), which a claim's repair
//!   loop (four passes) and a 3.7 claim both handle.
//! - Other processes (followers, a backup) see a commit when its pointer
//!   lands, about one round trip after the acknowledgement; the writer's own
//!   process sees it at once (the memtable install is unchanged).
//! - The janitor treats manifest bodies above the current pointer as live
//!   (their WAL segments and objects are kept), whatever their age.
//!
//! ## Storage format
//!
//! While the body acknowledgement is on, every manifest this writer commits
//! is stamped format [`crate::format::BODY_ACK_COMMIT_FORMAT`] (5): a release
//! that does not know an acknowledged commit can lack its pointer (3.7 and
//! older) refuses the namespace instead of acting on a pointer that is one
//! commit behind. A 3.8 writer started with the setting off relaxes the
//! stamp at its claim, after the claim's repair published every body; from
//! then on 3.7 can open the namespace again. Rolling back to 3.7 therefore
//! takes one start of 3.8 with `NAMIDB_COMMIT_ACK=pointer` first.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::OnceLock;

/// The setting: `pointer` (default, the 3.7 commit) or `body`.
pub const COMMIT_ACK_ENV: &str = "NAMIDB_COMMIT_ACK";

/// Where a write commit is acknowledged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitAck {
    /// After the pointer create (two round trips; 3.7).
    Pointer,
    /// After the WAL segment and manifest body (one round trip).
    Body,
}

impl CommitAck {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pointer => "pointer",
            Self::Body => "body",
        }
    }
}

/// Parse a `NAMIDB_COMMIT_ACK` value (`None`: not a valid value).
pub fn parse_commit_ack(raw: &str) -> Option<CommitAck> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "pointer" | "manifest" | "2" | "off" => Some(CommitAck::Pointer),
        "body" | "1" | "on" => Some(CommitAck::Body),
        _ => None,
    }
}

/// `Err` naming the variable when `NAMIDB_COMMIT_ACK` is set to something
/// this build does not know (the server refuses to start on it, so a typo
/// never silently keeps the slower or the newer protocol).
pub fn validate_commit_ack_env() -> std::result::Result<(), String> {
    match std::env::var(COMMIT_ACK_ENV) {
        Ok(raw) if parse_commit_ack(&raw).is_none() => Err(format!(
            "{COMMIT_ACK_ENV}={raw:?} is not valid: use `pointer` (default) or `body`"
        )),
        _ => Ok(()),
    }
}

/// 0 = no override, 1 = pointer, 2 = body.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Tests: force the acknowledgement point (`None` = the setting).
#[doc(hidden)]
pub fn set_commit_ack_for_tests(ack: Option<CommitAck>) {
    let raw = match ack {
        None => 0,
        Some(CommitAck::Pointer) => 1,
        Some(CommitAck::Body) => 2,
    };
    OVERRIDE.store(raw, Ordering::SeqCst);
}

/// The acknowledgement point this process commits with.
pub fn commit_ack() -> CommitAck {
    match OVERRIDE.load(Ordering::SeqCst) {
        1 => return CommitAck::Pointer,
        2 => return CommitAck::Body,
        _ => {}
    }
    static FROM_ENV: OnceLock<CommitAck> = OnceLock::new();
    *FROM_ENV.get_or_init(|| {
        std::env::var(COMMIT_ACK_ENV)
            .ok()
            .and_then(|raw| parse_commit_ack(&raw))
            .unwrap_or(CommitAck::Pointer)
    })
}

/// Whether write commits are acknowledged on the manifest body.
pub fn body_ack_enabled() -> bool {
    commit_ack() == CommitAck::Body
}

/// How many times an owed pointer create is tried before the session gives
/// up on it (the object-store client retries each attempt itself too).
pub(crate) const OWED_POINTER_ATTEMPTS: u32 = 8;

static ATTEMPTS_OVERRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Tests: try owed pointer creates `attempts` times (`None`: the default).
#[doc(hidden)]
pub fn set_owed_pointer_attempts_for_tests(attempts: Option<u32>) {
    ATTEMPTS_OVERRIDE.store(attempts.unwrap_or(0), Ordering::SeqCst);
}

pub(crate) fn owed_pointer_attempts() -> u32 {
    match ATTEMPTS_OVERRIDE.load(Ordering::SeqCst) {
        0 => OWED_POINTER_ATTEMPTS,
        n => n,
    }
}

/// First pause between owed pointer attempts; doubles up to
/// [`OWED_POINTER_MAX_BACKOFF`].
pub(crate) const OWED_POINTER_FIRST_BACKOFF: std::time::Duration =
    std::time::Duration::from_millis(50);
pub(crate) const OWED_POINTER_MAX_BACKOFF: std::time::Duration = std::time::Duration::from_secs(2);

static BODY_ACKS: AtomicU64 = AtomicU64::new(0);
static OWED_PUBLISHED: AtomicU64 = AtomicU64::new(0);
static OWED_PUBLISHED_BY_PEER: AtomicU64 = AtomicU64::new(0);
static OWED_RETRIES: AtomicU64 = AtomicU64::new(0);
static OWED_FAILURES: AtomicU64 = AtomicU64::new(0);
static OWED_WAITS: AtomicU64 = AtomicU64::new(0);
static OWED_WAIT_NANOS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_body_ack() {
    BODY_ACKS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_published(by_peer: bool) {
    if by_peer {
        OWED_PUBLISHED_BY_PEER.fetch_add(1, Ordering::Relaxed);
    } else {
        OWED_PUBLISHED.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn note_retry() {
    OWED_RETRIES.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_failure() {
    OWED_FAILURES.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_wait(waited: std::time::Duration) {
    OWED_WAITS.fetch_add(1, Ordering::Relaxed);
    OWED_WAIT_NANOS.fetch_add(
        u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
}

/// Process-wide counters of the body-acknowledged commit.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CommitAckStats {
    /// Commits acknowledged after the WAL segment and body alone.
    pub body_acks: u64,
    /// Owed pointers this process created.
    pub owed_published: u64,
    /// Owed pointers found already published with the same bytes (a peer's
    /// stall repair, or a create whose answer was lost).
    pub owed_published_by_peer: u64,
    /// Owed pointer attempts after the first.
    pub owed_retries: u64,
    /// Owed pointers given up on (the session was poisoned; the next claim
    /// publishes them).
    pub owed_failures: u64,
    /// Settles that found a pointer still owed (a commit, flush, claim or
    /// close that waited for it), and their total wait.
    pub owed_waits: u64,
    pub owed_wait_seconds: f64,
}

pub fn stats() -> CommitAckStats {
    CommitAckStats {
        body_acks: BODY_ACKS.load(Ordering::Relaxed),
        owed_published: OWED_PUBLISHED.load(Ordering::Relaxed),
        owed_published_by_peer: OWED_PUBLISHED_BY_PEER.load(Ordering::Relaxed),
        owed_retries: OWED_RETRIES.load(Ordering::Relaxed),
        owed_failures: OWED_FAILURES.load(Ordering::Relaxed),
        owed_waits: OWED_WAITS.load(Ordering::Relaxed),
        owed_wait_seconds: OWED_WAIT_NANOS.load(Ordering::Relaxed) as f64 / 1e9,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_documented_values() {
        assert_eq!(parse_commit_ack("pointer"), Some(CommitAck::Pointer));
        assert_eq!(parse_commit_ack(" Body "), Some(CommitAck::Body));
        assert_eq!(parse_commit_ack(""), Some(CommitAck::Pointer));
        assert_eq!(parse_commit_ack("manifest"), Some(CommitAck::Pointer));
        assert_eq!(parse_commit_ack("probe"), None);
        assert_eq!(parse_commit_ack("bdy"), None);
    }
}

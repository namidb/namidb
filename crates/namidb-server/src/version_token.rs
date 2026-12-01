//! Version tokens (read-your-writes plumbing), primary side.
//!
//! Every committed write moves the namespace to a new manifest version. A
//! client that carries the version it last saw can later ask any copy of the
//! namespace (a read replica, once one exists) to serve at least that
//! version. This module is the primary's half:
//!
//! * HTTP: every successful `/v0/cypher` answer carries
//!   `X-NamiDB-Version: <N>`, the published version once the statement
//!   finished: for a write, at or above the version that made it durable;
//!   for a read, at or above the version it read. A request may send
//!   `X-NamiDB-Min-Version: <N>`; a primary is always at its own head, so
//!   it only counts the header (and whether it named a version above the
//!   head, which means a recreated namespace or a token from elsewhere).
//! * Bolt: a bookmark in the closing summary of an auto-commit statement
//!   that wrote (before 3.6 only COMMIT carried one, which broke drivers'
//!   causal chaining over `session.run()` writes), bookmarks namespaced as
//!   `namidb:<namespace>:v<N>` (the old `namidb:v<N>` is still accepted),
//!   and the bookmarks a client sends parsed and handed to
//!   `Backend::await_version` (a no-op wait on a primary).
//!
//! Knobs: `NAMIDB_HTTP_VERSION_HEADER=0` drops the response header,
//! `NAMIDB_BOLT_AUTOCOMMIT_BOOKMARK=0` drops the auto-commit bookmark and
//! `NAMIDB_BOLT_BOOKMARK_FORMAT=legacy` emits `namidb:v<N>` bookmarks.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use axum::http::{HeaderMap, HeaderValue};
use axum::response::Response;
use namidb_bolt::Bookmark;

/// Response header with the namespace version a `/v0/cypher` answer reflects.
pub const VERSION_HEADER: &str = "x-namidb-version";
/// Request header with the lowest version the client accepts.
pub const MIN_VERSION_HEADER: &str = "x-namidb-min-version";

fn flag_off(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        let v = v.trim();
        v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")
    })
}

fn http_version_header_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !flag_off("NAMIDB_HTTP_VERSION_HEADER"))
}

fn auto_commit_bookmark_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !flag_off("NAMIDB_BOLT_AUTOCOMMIT_BOOKMARK"))
}

fn legacy_bookmark_format() -> bool {
    static LEGACY: OnceLock<bool> = OnceLock::new();
    *LEGACY.get_or_init(|| {
        std::env::var("NAMIDB_BOLT_BOOKMARK_FORMAT")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("legacy"))
    })
}

#[derive(Debug, Default)]
struct Counters {
    http_versions_sent: AtomicU64,
    http_min_version: AtomicU64,
    http_min_version_ahead: AtomicU64,
    http_min_version_malformed: AtomicU64,
    bolt_bookmarks_received: AtomicU64,
    bolt_bookmarks_ahead: AtomicU64,
    bolt_auto_commit_bookmarks: AtomicU64,
}

static COUNTERS: Counters = Counters {
    http_versions_sent: AtomicU64::new(0),
    http_min_version: AtomicU64::new(0),
    http_min_version_ahead: AtomicU64::new(0),
    http_min_version_malformed: AtomicU64::new(0),
    bolt_bookmarks_received: AtomicU64::new(0),
    bolt_bookmarks_ahead: AtomicU64::new(0),
    bolt_auto_commit_bookmarks: AtomicU64::new(0),
};

/// Stamp `X-NamiDB-Version` on a successful answer. `version` is read after
/// the statement finished.
pub(crate) fn stamp_version(mut response: Response, version: u64) -> Response {
    if http_version_header_enabled() && response.status().is_success() {
        response
            .headers_mut()
            .insert(VERSION_HEADER, HeaderValue::from(version));
        COUNTERS.http_versions_sent.fetch_add(1, Ordering::Relaxed);
    }
    response
}

/// The `X-NamiDB-Min-Version` a request carries: `Ok(None)` when absent,
/// `Err(())` when it is not a decimal version.
pub(crate) fn min_version_from_headers(headers: &HeaderMap) -> Result<Option<u64>, ()> {
    let Some(raw) = headers.get(MIN_VERSION_HEADER) else {
        return Ok(None);
    };
    raw.to_str()
        .ok()
        .map(str::trim)
        .filter(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|v| v.parse().ok())
        .map(Some)
        .ok_or(())
}

/// A primary's handling of `X-NamiDB-Min-Version`: always at its own head,
/// so nothing waits; the header is counted, a malformed one ignored.
pub(crate) fn observe_min_version(headers: &HeaderMap, current: impl FnOnce() -> u64) {
    match min_version_from_headers(headers) {
        Ok(None) => {}
        Ok(Some(min)) => {
            COUNTERS.http_min_version.fetch_add(1, Ordering::Relaxed);
            if min > current() {
                COUNTERS
                    .http_min_version_ahead
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        Err(()) => {
            COUNTERS
                .http_min_version_malformed
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// 3.6 c-write (SRV-8): [`observe_min_version`], after waiting (bounded)
/// for a pending writer claim when the request asks for a version above the
/// published one. See [`crate::claim_wait`].
pub(crate) async fn await_min_version(headers: &HeaderMap, cell: &namidb_storage::SnapshotCell) {
    if let Ok(Some(min)) = min_version_from_headers(headers) {
        crate::claim_wait::wait_for_version(cell, min).await;
    }
    observe_min_version(headers, || cell.manifest_version());
}

/// 3.6 c-write (SRV-8): the Bolt counterpart of [`await_min_version`].
pub(crate) async fn await_bookmarks(
    namespace: &str,
    bookmarks: &[Bookmark],
    cell: &namidb_storage::SnapshotCell,
) {
    if let Some(min) = Bookmark::min_version_for(bookmarks, namespace) {
        crate::claim_wait::wait_for_version(cell, min).await;
    }
    observe_bookmarks(namespace, bookmarks, Some(cell.manifest_version()));
}

/// The bookmark string for `version` of `namespace`.
pub(crate) fn bookmark_for(namespace: &str, version: u64) -> String {
    if legacy_bookmark_format() {
        Bookmark::format(None, version)
    } else {
        Bookmark::format(Some(namespace), version)
    }
}

/// The auto-commit write bookmark, unless disabled.
pub(crate) fn auto_commit_bookmark_for(namespace: &str, version: u64) -> Option<String> {
    if !auto_commit_bookmark_enabled() {
        return None;
    }
    COUNTERS
        .bolt_auto_commit_bookmarks
        .fetch_add(1, Ordering::Relaxed);
    Some(bookmark_for(namespace, version))
}

/// A primary's handling of the bookmarks a Bolt client sent: nothing waits;
/// they are counted, with those naming a version above `current` (when the
/// caller knows it).
pub(crate) fn observe_bookmarks(namespace: &str, bookmarks: &[Bookmark], current: Option<u64>) {
    COUNTERS
        .bolt_bookmarks_received
        .fetch_add(bookmarks.len() as u64, Ordering::Relaxed);
    if let (Some(min), Some(current)) = (Bookmark::min_version_for(bookmarks, namespace), current) {
        if min > current {
            COUNTERS
                .bolt_bookmarks_ahead
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// `(name, value)` of every version-token counter, for the metrics page.
pub(crate) fn counters() -> [(&'static str, u64); 7] {
    let c = &COUNTERS;
    [
        (
            "http_version_sent",
            c.http_versions_sent.load(Ordering::Relaxed),
        ),
        (
            "http_min_version",
            c.http_min_version.load(Ordering::Relaxed),
        ),
        (
            "http_min_version_ahead",
            c.http_min_version_ahead.load(Ordering::Relaxed),
        ),
        (
            "http_min_version_malformed",
            c.http_min_version_malformed.load(Ordering::Relaxed),
        ),
        (
            "bolt_bookmark_received",
            c.bolt_bookmarks_received.load(Ordering::Relaxed),
        ),
        (
            "bolt_bookmark_ahead",
            c.bolt_bookmarks_ahead.load(Ordering::Relaxed),
        ),
        (
            "bolt_auto_commit_bookmark",
            c.bolt_auto_commit_bookmarks.load(Ordering::Relaxed),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_version_header_parses_decimal_only() {
        let mut headers = HeaderMap::new();
        assert_eq!(min_version_from_headers(&headers), Ok(None));
        headers.insert(MIN_VERSION_HEADER, HeaderValue::from_static(" 42 "));
        assert_eq!(min_version_from_headers(&headers), Ok(Some(42)));
        for bad in ["-1", "v42", "", "4 2", "99999999999999999999999"] {
            headers.insert(MIN_VERSION_HEADER, HeaderValue::from_str(bad).unwrap());
            assert_eq!(min_version_from_headers(&headers), Err(()), "{bad:?}");
        }
    }

    #[test]
    fn bookmarks_round_trip_and_scope_by_namespace() {
        let namespaced = bookmark_for("acme", 7);
        assert_eq!(namespaced, "namidb:acme:v7");
        let parsed = Bookmark::parse(&namespaced).unwrap();
        assert_eq!(parsed.namespace.as_deref(), Some("acme"));
        assert_eq!(parsed.version, 7);
        let legacy = Bookmark::parse("namidb:v9").unwrap();
        assert_eq!((legacy.namespace, legacy.version), (None, 9));
        for foreign in [
            "FB:kcwQ",
            "namidb:",
            "namidb:v",
            "namidb:vx",
            "namidb:Acme:v1",
            "namidb:a:b:v1",
            "namidb:acme:7",
        ] {
            assert!(Bookmark::parse(foreign).is_none(), "{foreign}");
        }
        let all = [
            Bookmark::parse("namidb:acme:v7").unwrap(),
            Bookmark::parse("namidb:other:v90").unwrap(),
            Bookmark::parse("namidb:v3").unwrap(),
        ];
        assert_eq!(Bookmark::min_version_for(&all, "acme"), Some(7));
        assert_eq!(Bookmark::min_version_for(&all, "fresh"), Some(3));
        assert_eq!(Bookmark::min_version_for(&all[..2], "fresh"), None);
    }
}

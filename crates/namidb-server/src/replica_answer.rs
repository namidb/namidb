//! 3.6 gate round 3 (r3-replica): a replica read is bound by the staleness
//! contract when it answers, not only when it is admitted (v3-F2), and a
//! replica lets go of its leases as soon as it is asked to stop (F4).
//!
//! * A read takes a [`ReadTicket`] when it is admitted: the published version
//!   and when it was last confirmed as the head. When it answers, its
//!   snapshot's age is the time since that version was last confirmed (the
//!   follower remembers the published version and the one it replaced; an
//!   older one keeps the admission-time confirmation, which is never later
//!   than its last one). That age is the `X-NamiDB-Replica-Lag-Ms` header,
//!   and a 200 past `NAMIDB_REPLICA_MAX_STALENESS` becomes 503
//!   `replica_stale`. `NAMIDB_REPLICA_SNAPSHOT_AGE=0` keeps the 3.6.0-rc3
//!   check (the follower's current head age).
//! * A server error of a read that overlapped a store outage (the store was
//!   declared unreachable, [`namidb_storage::replica_liveness`]) or that
//!   answers while the head is past the bound (an admission queue timeout,
//!   a statement timeout, a store read failed fast) is answered 503
//!   `replica_stale` too: nothing ran that a retry on the primary repeats
//!   wrongly, and a routing gateway can fall back to the primary on it.
//! * The store watch is on by default with a silence of half the staleness
//!   bound (`NAMIDB_REPLICA_STORE_SILENCE`, a duration; `0` turns it off).

use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use axum::http::HeaderValue;
use axum::response::Response;
use namidb_bolt::BackendError;
use namidb_storage::replica_liveness::{LivenessStore, StoreLiveness};
use namidb_storage::replica_store::ReplicaStore;
use object_store::ObjectStore;

use crate::replica::{Refusal, ReplicaLink, LAG_HEADER, ROLE_HEADER};

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn knob_off(name: &str) -> bool {
    std::env::var(name).is_ok_and(|raw| matches!(raw.trim(), "0" | "false" | "off" | "no"))
}

/// `NAMIDB_REPLICA_SNAPSHOT_AGE=0`: the answer-time check and the lag header
/// use the follower's current head age (3.6.0-rc3).
pub(crate) fn snapshot_age_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !knob_off("NAMIDB_REPLICA_SNAPSHOT_AGE"))
}

/// `NAMIDB_REPLICA_STALE_ERRORS=0`: a read's server error is answered as
/// it is, even when the store was unreachable (3.6.0-rc3).
fn stale_errors_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !knob_off("NAMIDB_REPLICA_STALE_ERRORS"))
}

// ---------------------------------------------------------------------------
// Store watch.

/// Default silence before a replica's store is declared unreachable: half
/// the default staleness bound.
const DEFAULT_STORE_SILENCE: Duration = Duration::from_millis(2500);
/// Shortest silence a staleness bound derives (a tiny bound must not make
/// an ordinary slow GET an outage).
const MIN_STORE_SILENCE: Duration = Duration::from_millis(500);

/// The silence after which this process declares its replica store
/// unreachable: `NAMIDB_REPLICA_STORE_SILENCE` (`0`: never), else half of
/// the replica's staleness bound.
pub(crate) fn store_silence() -> Duration {
    if let Ok(raw) = std::env::var("NAMIDB_REPLICA_STORE_SILENCE") {
        match humantime::parse_duration(raw.trim()) {
            Ok(d) => return d,
            Err(_) if raw.trim() == "0" => return Duration::ZERO,
            Err(e) => {
                tracing::warn!(error = %e, "ignoring an unparsable NAMIDB_REPLICA_STORE_SILENCE")
            }
        }
    }
    crate::replica::boot_settings()
        .map(|s| (s.max_staleness / 2).max(MIN_STORE_SILENCE))
        .unwrap_or(DEFAULT_STORE_SILENCE)
}

/// Each watched replica store (keyed by the address of the store handed to
/// the namespace paths) and its watch.
static WATCHED: Mutex<Vec<(usize, Weak<StoreLiveness>)>> = Mutex::new(Vec::new());

fn key(store: &Arc<dyn ObjectStore>) -> usize {
    Arc::as_ptr(store) as *const () as usize
}

/// The read-only replica store over `store`, its reads watched with
/// `silence` (zero: unwatched).
pub(crate) fn watched_replica_store(
    store: Arc<dyn ObjectStore>,
    silence: Duration,
) -> Arc<dyn ObjectStore> {
    if silence.is_zero() {
        return ReplicaStore::wrap(store);
    }
    let live = StoreLiveness::new(silence);
    let wrapped = ReplicaStore::wrap(LivenessStore::wrap(store, Arc::clone(&live)));
    let mut watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    watched.retain(|(_, w)| w.strong_count() > 0);
    watched.push((key(&wrapped), Arc::downgrade(&live)));
    wrapped
}

/// The watch of a store [`watched_replica_store`] made.
pub(crate) fn liveness_of(store: &Arc<dyn ObjectStore>) -> Option<Arc<StoreLiveness>> {
    let k = key(store);
    let watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    watched
        .iter()
        .rev()
        .find(|(at, _)| *at == k)
        .and_then(|(_, w)| w.upgrade())
}

/// The budget of an admission's staleness refresh: one short look while the
/// store is declared unreachable.
pub(crate) fn stale_refresh_budget(link: &ReplicaLink) -> Duration {
    let budget = link.settings.stale_refresh_budget();
    match &link.liveness {
        Some(live) if live.unreachable() => budget
            .min(namidb_storage::replica_liveness::STATEMENT_GRACE + Duration::from_millis(50)),
        _ => budget,
    }
}

// ---------------------------------------------------------------------------
// Answer-time staleness.

/// What a read was admitted against.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadTicket {
    version: u64,
    confirmed_ms: u64,
    outage_epoch: u64,
}

impl ReplicaLink {
    /// Taken right after a read is admitted (its snapshot is this version or
    /// a later one).
    pub(crate) fn ticket(&self) -> ReadTicket {
        let (version, confirmed_ms) = self.follower.confirmation();
        ReadTicket {
            version,
            confirmed_ms,
            outage_epoch: self.liveness.as_ref().map_or(0, |l| l.epoch()),
        }
    }

    /// How old the read's snapshot is now (ms since its version was last
    /// confirmed as the head).
    pub(crate) fn snapshot_age_ms(&self, ticket: &ReadTicket) -> u64 {
        let confirmed = self
            .follower
            .version_confirmed_ms(ticket.version)
            .unwrap_or(0)
            .max(ticket.confirmed_ms);
        now_ms().saturating_sub(confirmed)
    }

    /// Whether the store was declared unreachable at any point since the
    /// ticket was taken.
    fn outage_overlapped(&self, ticket: &ReadTicket) -> bool {
        self.liveness
            .as_ref()
            .is_some_and(|l| l.unreachable() || l.epoch() != ticket.outage_epoch)
    }
}

/// What a read's answer turns into.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Served as it is, its snapshot `lag_ms` old.
    Serve { lag_ms: u64 },
    /// Refused `replica_stale`.
    Stale { lag_ms: u64 },
}

/// Judge a read's outcome: `ok` it produced rows, `server_error` it failed
/// for a reason that is not the statement's.
pub(crate) fn verdict(
    link: &ReplicaLink,
    ticket: &ReadTicket,
    ok: bool,
    server_error: bool,
) -> Verdict {
    let lag_ms = link.snapshot_age_ms(ticket);
    let bound = u64::try_from(link.settings.max_staleness.as_millis()).unwrap_or(u64::MAX);
    if ok && lag_ms > bound && crate::replica::stale_at_response_enabled() {
        return Verdict::Stale { lag_ms };
    }
    if server_error
        && stale_errors_enabled()
        && (link.outage_overlapped(ticket)
            || link.follower.head_age() > link.settings.max_staleness)
    {
        return Verdict::Stale {
            lag_ms: lag_ms.max(link.lag_ms()),
        };
    }
    Verdict::Serve { lag_ms }
}

/// The HTTP answer of a replica read.
pub(crate) fn answer_http(
    response: Response,
    link: &Arc<ReplicaLink>,
    ticket: &ReadTicket,
) -> Response {
    let status = response.status();
    match verdict(link, ticket, status.is_success(), status.is_server_error()) {
        Verdict::Stale { lag_ms } => {
            let mut refused = Refusal::Stale { lag_ms }.into_response();
            refused
                .headers_mut()
                .insert(LAG_HEADER, HeaderValue::from(lag_ms));
            refused
        }
        Verdict::Serve { lag_ms } => {
            let mut response = response;
            let headers = response.headers_mut();
            headers.insert(ROLE_HEADER, HeaderValue::from_static("replica"));
            headers.insert(LAG_HEADER, HeaderValue::from(lag_ms));
            response
        }
    }
}

/// The Bolt answer of a replica auto-commit read.
pub(crate) fn answer_bolt<T>(
    result: Result<T, BackendError>,
    link: &ReplicaLink,
    ticket: &ReadTicket,
) -> Result<T, BackendError> {
    if !snapshot_age_enabled() {
        return result;
    }
    let server_error = matches!(
        &result,
        Err(BackendError::Storage(_) | BackendError::Timeout(_) | BackendError::Other(_))
    );
    match verdict(link, ticket, result.is_ok(), server_error) {
        Verdict::Stale { lag_ms } => Err(Refusal::Stale { lag_ms }.into_bolt()),
        Verdict::Serve { .. } => result,
    }
}

// ---------------------------------------------------------------------------
// Shutdown (F4).

/// `NAMIDB_REPLICA_RELEASE_FIRST=0`: leases are released after the drains
/// (single-tenant: `NAMIDB_REPLICA_RELEASE_AFTER_SECS`; multi-tenant: only
/// on eviction), as 3.6.0-rc3 did.
fn release_first_enabled() -> bool {
    !knob_off("NAMIDB_REPLICA_RELEASE_FIRST")
}

/// Once a shutdown signal arrives, delete every followed namespace's lease
/// before the HTTP and Bolt drains run, so a supervisor's kill at the end
/// of its grace period cannot leave a lease pinning the primary's sweep for
/// its whole TTL. Reads still draining are served from their snapshots.
pub(crate) fn release_leases_on_shutdown(shutdown: tokio::sync::watch::Receiver<bool>) {
    if !release_first_enabled() || crate::replica::boot_settings().is_none() {
        return;
    }
    spawn_release_on_signal(shutdown, crate::replica::live_links);
}

/// Release the leases of `links()` once `shutdown` turns true; nothing when
/// the sender goes away without a signal.
pub(crate) fn spawn_release_on_signal(
    mut shutdown: tokio::sync::watch::Receiver<bool>,
    links: impl FnOnce() -> Vec<Arc<ReplicaLink>> + Send + 'static,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        if shutdown.wait_for(|stop| *stop).await.is_err() {
            return;
        }
        release_links(links()).await;
    })
}

/// Release (close) each link's lease, each bounded so one hung store
/// request cannot hold the rest.
async fn release_links(links: Vec<Arc<ReplicaLink>>) {
    let count = links.len();
    let mut releases = tokio::task::JoinSet::new();
    for link in links {
        releases.spawn(async move {
            if tokio::time::timeout(Duration::from_secs(5), link.release())
                .await
                .is_err()
            {
                tracing::warn!("replica lease release timed out at shutdown");
            }
        });
    }
    while releases.join_next().await.is_some() {}
    tracing::info!(namespaces = count, "replica leases released at shutdown");
}

pub(crate) fn render_metrics(out: &mut String) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_replica_store_outage_total A read replica's object store: times it was \
         declared unreachable (declared) and store reads failed fast meanwhile (failed_fast)."
    );
    let _ = writeln!(out, "# TYPE namidb_replica_store_outage_total counter");
    let _ = writeln!(
        out,
        "namidb_replica_store_outage_total{{kind=\"declared\"}} {}",
        namidb_storage::replica_liveness::declared_outages()
    );
    let _ = writeln!(
        out,
        "namidb_replica_store_outage_total{{kind=\"failed_fast\"}} {}",
        namidb_storage::replica_liveness::failed_fast()
    );
}

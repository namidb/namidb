//! Bolt per-request timeouts and explicit-transaction statements (3.6
//! c-bolt).
//!
//! * **`tx_timeout` on RUN and BEGIN.** Drivers send the timeout a client
//!   asked for (`session.run(q, timeout=...)`, `begin_transaction(timeout=)`,
//!   `@unit_of_work(timeout=...)`) in the message's `extra` map. It is
//!   resolved exactly like the HTTP `timeout_ms` field
//!   ([`crate::statement::effective_timeout`]): a request can always lower
//!   the server's timeout, and can raise it only up to
//!   `NAMIDB_WRITE_TIMEOUT_MAX` / `NAMIDB_QUERY_TIMEOUT_MAX`. An auto-commit
//!   RUN gets it per statement (reads, writes, their group ACK and commit
//!   tail, and each batch of `CALL { … } IN TRANSACTIONS`). A BEGIN's
//!   `tx_timeout` below the server's per-statement timeout (the write
//!   timeout, or the read timeout for a read-mode transaction) becomes the
//!   whole transaction's budget: its statements run under the transaction's
//!   deadline, and the session rolls the transaction back (releasing the
//!   writer) the moment it is spent, idle or not. A BEGIN `tx_timeout` at or
//!   above that timeout grants no budget: the transaction keeps the 3.5.5
//!   limits (each statement its server timeout, the transaction the idle and
//!   lifetime limits), because a whole-transaction budget capped at a
//!   per-statement timeout would end, sooner than 3.5.5 did, a transaction
//!   whose client asked for more time. `NAMIDB_BOLT_TX_TIMEOUT=0` ignores the
//!   field (3.5.5).
//! * **Explicit-transaction statements off the runtime.** A statement inside
//!   an explicit transaction used to execute on the connection's own task.
//!   That task is also the one that reads the socket, so while a CPU-bound
//!   statement ran a RESET or a disconnect was not even seen until the
//!   statement ended or hit its deadline, and the transaction kept the
//!   writer all that time. The statement now runs on a blocking-pool thread
//!   that owns the transaction's state while it runs and hands it back, so
//!   the connection keeps reading and a RESET or EOF raises the statement's
//!   cancel flag at once (as for auto-commit writes). The threads are
//!   bounded by the open write transactions (one per namespace: the writer
//!   lock) plus admitted reads. `NAMIDB_BOLT_TX_OFF_RUNTIME=0` runs them
//!   inline (3.5.5).

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use namidb_bolt::TxConfig;
use namidb_query::WriteProgress;

use crate::statement::{effective_timeout, query_timeout_max, write_timeout_max};

fn knob_on(name: &str) -> bool {
    !namidb_storage::background::env_flag_off(name)
}

/// `NAMIDB_BOLT_TX_TIMEOUT` (default on): honour RUN/BEGIN `tx_timeout`.
/// `0` keeps the server's timeouts for every Bolt statement (3.5.5). The
/// Bolt session reads the same variable and then does not even pass the
/// field on.
pub(crate) fn tx_timeout_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| knob_on("NAMIDB_BOLT_TX_TIMEOUT"))
}

/// `NAMIDB_BOLT_TX_OFF_RUNTIME` (default on): explicit-transaction
/// statements run on a blocking-pool thread. `0` runs them on the
/// connection's task (3.5.5).
pub(crate) fn tx_off_runtime() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| knob_on("NAMIDB_BOLT_TX_OFF_RUNTIME"))
}

// ─── Counters (exported through metrics.rs) ──────────────────────────────

static TIMEOUT_REQUESTS: AtomicU64 = AtomicU64::new(0);
static TIMEOUT_CLAMPED: AtomicU64 = AtomicU64::new(0);
static TX_EXPIRED_AT_COMMIT: AtomicU64 = AtomicU64::new(0);
static TX_STATEMENTS_OFF_RUNTIME: AtomicU64 = AtomicU64::new(0);

/// Bolt RUN/BEGIN requests whose `tx_timeout` set the statement's or the
/// transaction's timeout.
pub fn timeout_requests() -> u64 {
    TIMEOUT_REQUESTS.load(Ordering::Relaxed)
}

/// Of those, the ones that asked for more than the server allows and were
/// capped.
pub fn timeout_clamped() -> u64 {
    TIMEOUT_CLAMPED.load(Ordering::Relaxed)
}

/// COMMITs refused because the transaction's `tx_timeout` had run out.
pub fn tx_expired_at_commit() -> u64 {
    TX_EXPIRED_AT_COMMIT.load(Ordering::Relaxed)
}

/// Explicit-transaction statements that ran on a blocking-pool thread.
pub fn tx_statements_off_runtime() -> u64 {
    TX_STATEMENTS_OFF_RUNTIME.load(Ordering::Relaxed)
}

pub(crate) fn note_expired_at_commit() {
    TX_EXPIRED_AT_COMMIT.fetch_add(1, Ordering::Relaxed);
}

// ─── Resolution ──────────────────────────────────────────────────────────

/// The client's `tx_timeout` in whole milliseconds, `None` when it sent
/// none, sent `0` (drivers: "no timeout", which here means the server's), or
/// the knob is off.
fn requested_ms(config: &TxConfig) -> Option<u64> {
    if !tx_timeout_enabled() {
        return None;
    }
    config
        .timeout
        .map(|t| u64::try_from(t.as_millis()).unwrap_or(u64::MAX))
        .filter(|ms| *ms > 0)
}

fn note_request(requested_ms: u64, granted: &[Duration]) {
    TIMEOUT_REQUESTS.fetch_add(1, Ordering::Relaxed);
    let requested = Duration::from_millis(requested_ms);
    if granted.iter().any(|granted| *granted < requested) {
        TIMEOUT_CLAMPED.fetch_add(1, Ordering::Relaxed);
    }
}

/// The timeouts one auto-commit Bolt statement runs under.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoltTimeouts {
    /// Write statements: the apply, the group ACK wait and the commit tail.
    pub(crate) write: Duration,
    /// Read statements, counted from the RUN's arrival.
    pub(crate) query: Duration,
}

impl BoltTimeouts {
    /// The server's own timeouts.
    pub(crate) fn server(write: Duration, query: Duration) -> Self {
        Self { write, query }
    }

    /// The server's timeouts adjusted by the RUN's `tx_timeout`, clamped
    /// like the HTTP `timeout_ms`.
    pub(crate) fn resolve(config: &TxConfig, write: Duration, query: Duration) -> Self {
        let Some(ms) = requested_ms(config) else {
            return Self::server(write, query);
        };
        let resolved = Self {
            write: effective_timeout(Some(ms), write, write_timeout_max()),
            query: effective_timeout(Some(ms), query, query_timeout_max()),
        };
        note_request(ms, &[resolved.write, resolved.query]);
        resolved
    }

    /// The write deadline of a statement starting now.
    pub(crate) fn write_deadline(&self) -> Option<std::time::Instant> {
        crate::statement::deadline_after(self.write)
    }
}

/// The budget a BEGIN's `tx_timeout` grants the whole transaction, `None`
/// when it asked for none or for at least the server's per-statement timeout
/// (`write`, or `query` for a read-mode transaction; zero means none).
///
/// The budget only ever lowers what the transaction had in 3.5.5: there each
/// statement got the full per-statement timeout and the transaction lived
/// until the idle or lifetime limits. Clamping a larger request to the
/// per-statement timeout and applying it to the whole transaction, think
/// time included, would roll back sooner a transaction whose client asked
/// for more time (PCSB-2), so such a request keeps the server's limits.
pub(crate) fn tx_budget(
    config: &TxConfig,
    read_only: bool,
    write: Duration,
    query: Duration,
) -> Option<Duration> {
    let ms = requested_ms(config)?;
    let statement = if read_only { query } else { write };
    let requested = Duration::from_millis(ms);
    let lowers = statement.is_zero() || requested < statement;
    let budget = lowers.then_some(requested);
    // Without a budget each statement still runs under `statement`.
    note_request(ms, &[budget.unwrap_or(statement)]);
    budget
}

// ─── A stopped write says how far it got ─────────────────────────────────

/// The Bolt message of a write statement that ran out of time: its limit,
/// how long it ran, that nothing was committed, how far it got, and how to
/// fit under the limit — the same facts the HTTP 504 body carries.
pub(crate) fn write_timeout_message(
    progress: &WriteProgress,
    limit: Duration,
    elapsed: Duration,
    in_tx: bool,
) -> String {
    let limit_part = if limit.is_zero() {
        String::new()
    } else {
        format!(" (limit {} ms)", limit.as_millis())
    };
    let committed = if in_tx {
        "nothing was committed and the transaction was rolled back"
    } else {
        "nothing was committed"
    };
    let max = write_timeout_max();
    let raise = if tx_timeout_enabled() && max > limit {
        format!(
            ", or send a larger tx_timeout (this server allows up to {} ms)",
            max.as_millis()
        )
    } else {
        String::new()
    };
    format!(
        "write statement exceeded the configured timeout{limit_part} after {} ms; {committed}; \
         before it stopped it had reached {} nodes created, {} relationships created, {} \
         properties set, {} nodes deleted, {} relationships deleted, {} labels set; split the \
         statement so each part stays under the limit{raise}",
        elapsed.as_millis(),
        progress.nodes_created,
        progress.edges_created,
        progress.properties_set,
        progress.nodes_deleted,
        progress.edges_deleted,
        progress.labels_set,
    )
}

// ─── Explicit-transaction statements off the runtime ─────────────────────

/// Whether [`run_tx_statement`] moves its statement to a blocking-pool
/// thread here (the knob is on and the runtime is multi-threaded).
pub(crate) fn tx_statement_moves() -> bool {
    tx_off_runtime()
        && tokio::runtime::Handle::try_current()
            .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
}

/// Run one explicit-transaction statement (`fut`, which owns the
/// transaction's state, plan and parameters and hands the state back) on a
/// blocking-pool thread under the cancel flag in scope, so the connection's
/// task keeps reading the socket and sees a RESET or EOF while it runs.
/// Dropping the returned future does not stop the statement; the caller
/// raises the cancel flag and awaits it. The memory budget and deadline
/// must be scoped inside `fut`. Inline on a current-thread runtime or with
/// `NAMIDB_BOLT_TX_OFF_RUNTIME=0`.
pub(crate) async fn run_tx_statement<T, F>(fut: F) -> T
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    if !tx_statement_moves() {
        return fut.await;
    }
    let handle = tokio::runtime::Handle::current();
    TX_STATEMENTS_OFF_RUNTIME.fetch_add(1, Ordering::Relaxed);
    let flag = namidb_storage::cancel::current_cancel_flag();
    let worker = tokio::task::spawn_blocking(move || match flag {
        Some(flag) => handle.block_on(namidb_storage::cancel::with_cancel_flag(flag, fut)),
        None => handle.block_on(fut),
    });
    match worker.await {
        Ok(output) => output,
        Err(error) => match error.try_into_panic() {
            Ok(panic) => std::panic::resume_unwind(panic),
            // Only a runtime shutting down cancels a blocking task; park, as
            // `statement::run_write_off_runtime` does.
            Err(error) => {
                tracing::warn!(%error, "transaction statement thread cancelled by shutdown");
                std::future::pending().await
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(ms: Option<u64>) -> TxConfig {
        TxConfig {
            timeout: ms.map(Duration::from_millis),
            metadata: None,
        }
    }

    // Unset NAMIDB_*_TIMEOUT_MAX (the test environment): a request can only
    // lower the server's timeout.
    #[test]
    fn a_tx_timeout_lowers_and_is_clamped_like_http_timeout_ms() {
        let write = Duration::from_secs(30);
        let query = Duration::from_secs(10);
        let lowered = BoltTimeouts::resolve(&config(Some(250)), write, query);
        assert_eq!(lowered.write, Duration::from_millis(250));
        assert_eq!(lowered.query, Duration::from_millis(250));
        let raised = BoltTimeouts::resolve(&config(Some(3_600_000)), write, query);
        assert_eq!(
            raised.write, write,
            "no max configured: never above the server's"
        );
        assert_eq!(raised.query, query);
        for unset in [None, Some(0)] {
            let server = BoltTimeouts::resolve(&config(unset), write, query);
            assert_eq!((server.write, server.query), (write, query));
        }
        // A server without a timeout lets the client set one.
        let unbounded = BoltTimeouts::resolve(&config(Some(500)), Duration::ZERO, Duration::ZERO);
        assert_eq!(unbounded.write, Duration::from_millis(500));

        assert_eq!(tx_budget(&config(None), false, write, query), None);
        assert_eq!(
            tx_budget(&config(Some(400)), false, write, query),
            Some(Duration::from_millis(400))
        );
        assert_eq!(
            tx_budget(&config(Some(5_000)), true, write, query),
            Some(Duration::from_millis(5_000)),
            "a read-mode transaction is lowered below the read timeout"
        );
        // PCSB-2: a request at or above the per-statement timeout must not
        // become a whole-transaction budget capped at that timeout (3.5.5
        // kept such a transaction open across many statements).
        assert_eq!(
            tx_budget(&config(Some(60_000)), true, write, query),
            None,
            "a read-mode transaction asking for more than the read timeout keeps 3.5.5 limits"
        );
        for ms in [30_000, 600_000] {
            assert_eq!(
                tx_budget(&config(Some(ms)), false, write, query),
                None,
                "BEGIN tx_timeout {ms} ms >= the write timeout grants no budget"
            );
        }
        // A server without a per-statement timeout: any request lowers it.
        assert_eq!(
            tx_budget(&config(Some(600_000)), false, Duration::ZERO, query),
            Some(Duration::from_millis(600_000))
        );
        assert_eq!(
            tx_budget(&config(Some(0)), false, write, query),
            None,
            "0 means the server's own timeouts, not a budget"
        );
    }

    #[test]
    fn the_write_timeout_message_carries_limit_elapsed_and_progress() {
        let progress = WriteProgress {
            nodes_created: 7,
            properties_set: 14,
            ..Default::default()
        };
        let message = write_timeout_message(
            &progress,
            Duration::from_millis(300),
            Duration::from_millis(312),
            true,
        );
        for part in [
            "exceeded the configured timeout (limit 300 ms) after 312 ms",
            "nothing was committed and the transaction was rolled back",
            "7 nodes created",
            "14 properties set",
            "split the statement",
        ] {
            assert!(message.contains(part), "{part:?} missing from {message:?}");
        }
    }
}

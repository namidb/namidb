//! Bolt listener for `namidb-server`.
//!
//! Wires [`namidb_bolt::Session`] up to the writer session that the
//! HTTP router already owns, so both protocols share one
//! `WriterSession` per process (single-writer invariant from RFC-001).
//!
//! Most of the heavy lifting lives in `namidb-bolt`. This module
//! supplies the [`Backend`] adapter and the `accept()` loop.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use namidb_bolt::{
    AuthPolicy, Authenticator, Backend, BackendError, BoltError, DecodeAdmissionGuard,
    MessageMemoryBudget, RunCancellation, RunOutcome, ServerInfo, Session, StatementType, TxConfig,
    Value, DEFAULT_MESSAGE_MEMORY_BUDGET_BYTES, MESSAGE_MEMORY_BYTES_PER_WIRE_BYTE,
};
use namidb_query::{
    execute_with_limits, execute_write_staged_reporting, ExecError, LowerError, Params, ParseError,
    Row, WriteOutcome,
};
use namidb_storage::{PinnedSnapshot, WriterSession};
use tokio::sync::{Mutex, OwnedMutexGuard};
use tracing::{error, info, warn};
use uuid::Uuid;

use crate::auth::{AuthConfig, Principal};
use crate::metrics::{Protocol, QueryKind, WriterLockKind};
use crate::AppState;

/// One executed Bolt query, classified for metrics: read vs write (`None` if
/// it failed before planning), the wall-clock it took (up to the end of
/// execution, excluding any write-stall sleep), and the outcome the protocol
/// returns to the driver.
/// Typed failure for writes rejected while the namespace's local
/// persistence is degraded (spool disk full/unwritable — the flush cannot
/// drain the memtable). Distinct from `writer_busy_error`: this one is not
/// resolved by retrying, so it carries the operator-facing reason. Mirrors
/// HTTP's 507. 3.8 W6: `[storage_degraded]`, a DatabaseError (it was a
/// TransientError, which drivers retry on their own).
fn persistence_degraded_error(reason: &str) -> BackendError {
    crate::refusal::Refusal::new("storage_degraded", format!("namespace degraded: {reason}"))
        .into_bolt()
}

/// The uniform transient failure for a foreground writer-lock timeout
/// (`[writer_busy] ...; retry after N ms`).
fn writer_busy_error() -> BackendError {
    crate::writer_busy_refusal().into_bolt()
}

fn memory_pressure_error(pressure: crate::memory::MemoryPressure) -> BackendError {
    crate::memory_pressure_refusal(pressure).into_bolt()
}

/// 3.8 W6: the `[overloaded]` failure of a read the admission queue turned
/// away, with a `retry after N ms` from the queue's drain rate.
fn admission_exhausted_error(gate: &str) -> BackendError {
    crate::admission_exhausted_refusal(gate).into_bolt()
}

struct RunObservation {
    kind: Option<QueryKind>,
    elapsed: std::time::Duration,
    result: std::result::Result<RunOutcome, BackendError>,
}

fn disconnected_observation(
    started: std::time::Instant,
    kind: Option<QueryKind>,
) -> RunObservation {
    RunObservation {
        kind,
        elapsed: started.elapsed(),
        result: Err(BackendError::Other(
            "Bolt client disconnected or reset the session while RUN was executing".into(),
        )),
    }
}

/// In-flight explicit transaction (BEGIN..COMMIT/ROLLBACK).
enum TxState {
    /// The default access mode. Holds the global writer lock for the whole
    /// transaction so no other writer (nor the flush / compaction tasks) can
    /// commit a half-built batch in the middle of it. Staged statements live
    /// in the writer's pending batch and are made durable in one commit at
    /// COMMIT, or dropped at ROLLBACK.
    Write {
        writer: OwnedMutexGuard<WriterSession>,
        /// Whether any statement staged a mutation, so ROLLBACK only
        /// discards when there is something to discard.
        staged: bool,
    },
    /// BEGIN with access mode `r`, which drivers send for every managed
    /// read (`session.execute_read`). Statements read the snapshot published
    /// at BEGIN, so the transaction neither waits for nor holds the writer
    /// lock, and writes are rejected.
    Read { snapshot: PinnedSnapshot },
}

/// 3.6 c-bolt: an explicit transaction's state while one of its statements
/// runs off the connection's task ([`crate::bolt_timeout::run_tx_statement`]).
/// It is handed back to the transaction slot with [`TxHome::reclaim`]. If it
/// never is (the statement's future was dropped), dropping it discards what
/// the transaction staged, so the next unrelated commit cannot seal it, and
/// then releases the writer.
struct TxHome(Option<TxState>);

impl TxHome {
    fn new(tx: TxState) -> Self {
        Self(Some(tx))
    }

    fn tx(&mut self) -> &mut TxState {
        self.0
            .as_mut()
            .expect("transaction state is present until reclaimed")
    }

    fn reclaim(mut self) -> TxState {
        self.0.take().expect("transaction state is reclaimed once")
    }
}

impl Drop for TxHome {
    fn drop(&mut self) {
        if let Some(TxState::Write { writer, .. }) = self.0.as_mut() {
            let _ = writer.discard_batch();
        }
    }
}

/// Adapter that drives Bolt `RUN` requests against the shared
/// [`WriterSession`]. One is created per connection.
pub struct ServerBackend {
    state: AppState,
    /// Per-connection explicit-transaction slot. `None` outside BEGIN..END.
    tx: Mutex<Option<TxState>>,
    /// The authenticated principal for this connection, set by the paired
    /// [`TokenAuthenticator`] at LOGON. `None` until authenticated (open mode
    /// leaves it `None`, which `principal()` resolves to an anonymous
    /// read-write caller). A `std::sync::Mutex` so the write gate reads it
    /// without an `.await`; per-connection, so never contended.
    principal: Arc<std::sync::Mutex<Option<Principal>>>,
    /// The admission the last request decode started outside an explicit
    /// transaction, handed to the auto-commit RUN it decoded so the decode
    /// headroom wait and the RUN's own waits share one deadline.
    pending_admission: std::sync::Mutex<Option<crate::RequestAdmission>>,
    /// 3.6 c-bolt: the open transaction's `tx_timeout` budget and when it
    /// runs out. `None` without one (its statements then get the server's
    /// per-statement timeouts) and outside a transaction.
    tx_budget: std::sync::Mutex<Option<(std::time::Instant, std::time::Duration)>>,
}

impl ServerBackend {
    pub fn new(state: AppState, principal: Arc<std::sync::Mutex<Option<Principal>>>) -> Self {
        Self {
            state,
            tx: Mutex::new(None),
            principal,
            pending_admission: std::sync::Mutex::new(None),
            tx_budget: std::sync::Mutex::new(None),
        }
    }

    fn tx_budget(&self) -> Option<(std::time::Instant, std::time::Duration)> {
        *self
            .tx_budget
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn set_tx_budget(&self, budget: Option<std::time::Duration>) {
        *self
            .tx_budget
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            budget.map(|budget| (std::time::Instant::now() + budget, budget));
    }

    /// The deadline and limit of a write statement inside the open
    /// transaction: the transaction's `tx_timeout` when it has one, else the
    /// server's write timeout from now.
    fn tx_write_limits(&self) -> (Option<std::time::Instant>, std::time::Duration) {
        match self.tx_budget() {
            Some((deadline, budget)) => (Some(deadline), budget),
            None => (self.state.write_deadline(), self.state.write_timeout),
        }
    }

    /// The server's own Bolt statement timeouts.
    fn server_timeouts(&self) -> crate::bolt_timeout::BoltTimeouts {
        crate::bolt_timeout::BoltTimeouts::server(
            self.state.write_timeout,
            self.state.query_timeout,
        )
    }

    /// [`Self::tx_write_limits`] for a read inside the open transaction.
    fn tx_query_deadline(&self) -> Option<std::time::Instant> {
        match self.tx_budget() {
            Some((deadline, _)) => Some(deadline),
            None => self.state.query_deadline(),
        }
    }

    /// The admission window for this server's read timeout.
    fn admission_window(&self) -> std::time::Duration {
        crate::admission_window(self.state.query_timeout)
    }

    /// The admission of the auto-commit RUN starting now: the one its
    /// request decode began, when that is still current, else a fresh one.
    fn take_run_admission(&self) -> crate::RequestAdmission {
        let window = self.admission_window();
        let pending = self
            .pending_admission
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        match pending {
            Some(admission) if admission.arrived.elapsed() <= window => admission,
            _ => crate::RequestAdmission::starting_now(window),
        }
    }

    /// The connection's authenticated principal, or an anonymous read-write
    /// principal when unauthenticated (open mode).
    fn principal(&self) -> Principal {
        self.principal
            .lock()
            .expect("bolt principal lock poisoned")
            .clone()
            .unwrap_or_else(Principal::anonymous_rw)
    }

    /// Consult the pre-execution authorization hook for `plan`. Returns
    /// `Some(Forbidden)` to deny (mapped to a Bolt `Forbidden` error), `None`
    /// to allow. Mirrors the HTTP `authz.check` call so the Bolt path is NOT a
    /// policy bypass (NoOp default ⇒ always allows).
    async fn authz_denied(&self, plan: &namidb_query::LogicalPlan) -> Option<BackendError> {
        match self
            .state
            .authz
            .check(&self.principal(), &self.state.namespace, plan)
            .await
        {
            Ok(()) => None,
            Err(denied) => Some(BackendError::Forbidden(denied.to_string())),
        }
    }

    /// `Some(error)` when the connection's principal may not write, to reject a
    /// write before it touches the writer lock.
    fn write_forbidden(&self) -> Option<BackendError> {
        (!self.principal().allows_write()).then(|| {
            BackendError::Forbidden("this token is read-only; write queries are forbidden".into())
        })
    }

    /// Bolt shape for `CREATE VECTOR INDEX`: gate on role, run the DDL via
    /// the shared storage helper, return an empty `RunOutcome` tagged
    /// `Schema`. Auto-commit only — the in-transaction path rejects DDL
    /// (a schema command commits immediately and cannot be rolled back).
    #[cfg(feature = "vector-index")]
    async fn run_create_vector_index(
        &self,
        cvi: &namidb_query::parser::ast::CreateVectorIndexClause,
        started: std::time::Instant,
    ) -> RunObservation {
        if let Some(err) = self.write_forbidden() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(err),
            };
        }
        // Authorization hook for the schema op (DDL is intercepted pre-plan).
        let op = crate::authz::SchemaOp::CreateVectorIndex {
            name: &cvi.name.name,
            label: &cvi.label.name,
            property: &cvi.property.name,
        };
        if let Err(denied) = self
            .state
            .authz
            .check_schema(&self.principal(), &self.state.namespace, op)
            .await
        {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Forbidden(denied.to_string())),
            };
        }
        if let Some(reason) = self.state.writer_health.persistence_degraded_reason() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(persistence_degraded_error(&reason)),
            };
        }
        // The flush before the DDL runs without the writer (rW3-1/xConc-4),
        // one off-lock flush build of the namespace at a time.
        let may_create = crate::vector_index_ddl_creates(
            &self.state.snapshot.load().arc().manifest().manifest,
            cvi,
        );
        let slot = crate::search_ddl_flush_slot(&self.state.compaction_scheduler, may_create).await;
        let Some(writer) = self.state.lock_writer_bounded(WriterLockKind::Bolt).await else {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(writer_busy_error()),
            };
        };
        let creates = crate::vector_index_ddl_creates(&writer.snapshot().manifest().manifest, cvi);
        let preflush = crate::begin_flush_before_search_index_ddl(writer, creates, slot).await;
        let Some(mut writer) = self.state.lock_writer_bounded(WriterLockKind::Bolt).await else {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(writer_busy_error()),
            };
        };
        let result =
            crate::apply_create_vector_index(&mut writer, &self.state.snapshot, cvi, preflush)
                .await;
        if let Err(e) = &result {
            // Reopen a fenced/poisoned session in place under the held lock
            // (no-op for user errors like a duplicate index name).
            crate::recovery::recover_writer_if_needed(
                &mut writer,
                &self.state.snapshot,
                &self.state.writer_health,
                &self.state.namespace,
                e,
            )
            .await;
        }
        drop(writer);
        if result.is_ok() {
            self.schedule_new_search_index_build();
        }
        let elapsed = started.elapsed();
        match result {
            Ok(_) => RunObservation {
                kind: Some(QueryKind::Write),
                elapsed,
                result: Ok(RunOutcome {
                    fields: vec![],
                    rows: vec![],
                    statement_type: StatementType::Schema,
                    counters: BTreeMap::new(),
                    retained: None,
                }),
            },
            Err(e) => {
                // A duplicate name/target is a user (semantic) error; a fence
                // or lost CAS is a transient storage error.
                let is_user = matches!(
                    &e,
                    namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_)
                );
                let err = if is_user {
                    BackendError::Semantic(e.to_string())
                } else {
                    map_storage_err(e)
                };
                RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed,
                    result: Err(err),
                }
            }
        }
    }

    /// The registry incarnation a maintenance task started for this session
    /// belongs to (review xConc-1): `Some(None)` single-tenant, where there
    /// is none, and `None` when the incarnation was evicted (start nothing).
    fn build_owner(&self) -> Option<Option<Arc<crate::registry::NamespaceState>>> {
        match &self.state.incarnation {
            None => Some(None),
            Some(incarnation) => incarnation.upgrade().map(Some),
        }
    }

    /// 3.8 W3: schedule the base build of an index this session created.
    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    fn schedule_new_search_index_build(&self) {
        let Some(owner) = self.build_owner() else {
            return;
        };
        crate::maintenance::schedule_new_search_index_build(
            &self.state.compaction_scheduler,
            &self.state.writer,
            &self.state.snapshot,
            &self.state.writer_health,
            &self.state.namespace,
            &self.state.metrics,
            owner.as_deref(),
        );
    }

    /// Bolt shape for `CREATE FULLTEXT INDEX` (mirrors `run_create_vector_index`).
    #[cfg(feature = "text-index")]
    async fn run_create_fulltext_index(
        &self,
        cfi: &namidb_query::parser::ast::CreateFulltextIndexClause,
        started: std::time::Instant,
    ) -> RunObservation {
        if let Some(err) = self.write_forbidden() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(err),
            };
        }
        let props: Vec<String> = cfi.properties.iter().map(|p| p.name.clone()).collect();
        let op = crate::authz::SchemaOp::CreateFulltextIndex {
            name: &cfi.name.name,
            label: &cfi.label.name,
            properties: &props,
        };
        if let Err(denied) = self
            .state
            .authz
            .check_schema(&self.principal(), &self.state.namespace, op)
            .await
        {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Forbidden(denied.to_string())),
            };
        }
        if let Some(reason) = self.state.writer_health.persistence_degraded_reason() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(persistence_degraded_error(&reason)),
            };
        }
        // The flush before the DDL runs without the writer (rW3-1/xConc-4),
        // one off-lock flush build of the namespace at a time.
        let may_create = crate::text_index_ddl_creates(
            &self.state.snapshot.load().arc().manifest().manifest,
            cfi,
        );
        let slot = crate::search_ddl_flush_slot(&self.state.compaction_scheduler, may_create).await;
        let Some(writer) = self.state.lock_writer_bounded(WriterLockKind::Bolt).await else {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(writer_busy_error()),
            };
        };
        let creates = crate::text_index_ddl_creates(&writer.snapshot().manifest().manifest, cfi);
        let preflush = crate::begin_flush_before_search_index_ddl(writer, creates, slot).await;
        let Some(mut writer) = self.state.lock_writer_bounded(WriterLockKind::Bolt).await else {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(writer_busy_error()),
            };
        };
        let result =
            crate::apply_create_fulltext_index(&mut writer, &self.state.snapshot, cfi, preflush)
                .await;
        if let Err(e) = &result {
            // Reopen a fenced/poisoned session in place under the held lock
            // (no-op for user errors like a duplicate index name), as the
            // vector DDL does.
            crate::recovery::recover_writer_if_needed(
                &mut writer,
                &self.state.snapshot,
                &self.state.writer_health,
                &self.state.namespace,
                e,
            )
            .await;
        }
        drop(writer);
        if result.is_ok() {
            self.schedule_new_search_index_build();
        }
        let elapsed = started.elapsed();
        match result {
            Ok(_) => RunObservation {
                kind: Some(QueryKind::Write),
                elapsed,
                result: Ok(RunOutcome {
                    fields: vec![],
                    rows: vec![],
                    statement_type: StatementType::Schema,
                    counters: BTreeMap::new(),
                    retained: None,
                }),
            },
            Err(e) => {
                let is_user = matches!(
                    &e,
                    namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_)
                );
                let err = if is_user {
                    BackendError::Semantic(e.to_string())
                } else {
                    map_storage_err(e)
                };
                RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed,
                    result: Err(err),
                }
            }
        }
    }

    /// Bolt shape for `DROP VECTOR INDEX` (mirrors `run_create_vector_index`,
    /// same authz treatment as CREATE).
    #[cfg(feature = "vector-index")]
    async fn run_drop_vector_index(
        &self,
        dvi: &namidb_query::parser::ast::DropVectorIndexClause,
        started: std::time::Instant,
    ) -> RunObservation {
        if let Some(err) = self.write_forbidden() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(err),
            };
        }
        let op = crate::authz::SchemaOp::DropVectorIndex {
            name: &dvi.name.name,
        };
        if let Err(denied) = self
            .state
            .authz
            .check_schema(&self.principal(), &self.state.namespace, op)
            .await
        {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Forbidden(denied.to_string())),
            };
        }
        if let Some(reason) = self.state.writer_health.persistence_degraded_reason() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(persistence_degraded_error(&reason)),
            };
        }
        let Some(mut writer) = self.state.lock_writer_bounded(WriterLockKind::Bolt).await else {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(writer_busy_error()),
            };
        };
        let result = crate::apply_drop_vector_index(&mut writer, &self.state.snapshot, dvi).await;
        if let Err(e) = &result {
            // Reopen a fenced/poisoned session in place under the held lock
            // (no-op for user errors like a duplicate index name).
            crate::recovery::recover_writer_if_needed(
                &mut writer,
                &self.state.snapshot,
                &self.state.writer_health,
                &self.state.namespace,
                e,
            )
            .await;
        }
        drop(writer);
        let elapsed = started.elapsed();
        match result {
            Ok(_) => RunObservation {
                kind: Some(QueryKind::Write),
                elapsed,
                result: Ok(RunOutcome {
                    fields: vec![],
                    rows: vec![],
                    statement_type: StatementType::Schema,
                    counters: BTreeMap::new(),
                    retained: None,
                }),
            },
            Err(e) => {
                // A missing index (without IF EXISTS) is a user (semantic)
                // error; a fence or lost CAS is a transient storage error.
                let is_user = matches!(
                    &e,
                    namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_)
                );
                let err = if is_user {
                    BackendError::Semantic(e.to_string())
                } else {
                    map_storage_err(e)
                };
                RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed,
                    result: Err(err),
                }
            }
        }
    }

    /// Bolt shape for `DROP INDEX` / `DROP FULLTEXT INDEX` (mirrors
    /// `run_drop_vector_index`).
    #[cfg(feature = "text-index")]
    async fn run_drop_fulltext_index(
        &self,
        dfi: &namidb_query::parser::ast::DropFulltextIndexClause,
        started: std::time::Instant,
    ) -> RunObservation {
        if let Some(err) = self.write_forbidden() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(err),
            };
        }
        let op = crate::authz::SchemaOp::DropFulltextIndex {
            name: &dfi.name.name,
        };
        if let Err(denied) = self
            .state
            .authz
            .check_schema(&self.principal(), &self.state.namespace, op)
            .await
        {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Forbidden(denied.to_string())),
            };
        }
        if let Some(reason) = self.state.writer_health.persistence_degraded_reason() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(persistence_degraded_error(&reason)),
            };
        }
        let Some(mut writer) = self.state.lock_writer_bounded(WriterLockKind::Bolt).await else {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(writer_busy_error()),
            };
        };
        let result = crate::apply_drop_fulltext_index(&mut writer, &self.state.snapshot, dfi).await;
        if let Err(e) = &result {
            // Reopen a fenced/poisoned session in place under the held lock
            // (no-op for user errors like a duplicate index name).
            crate::recovery::recover_writer_if_needed(
                &mut writer,
                &self.state.snapshot,
                &self.state.writer_health,
                &self.state.namespace,
                e,
            )
            .await;
        }
        drop(writer);
        let elapsed = started.elapsed();
        match result {
            Ok(_) => RunObservation {
                kind: Some(QueryKind::Write),
                elapsed,
                result: Ok(RunOutcome {
                    fields: vec![],
                    rows: vec![],
                    statement_type: StatementType::Schema,
                    counters: BTreeMap::new(),
                    retained: None,
                }),
            },
            Err(e) => {
                let is_user = matches!(
                    &e,
                    namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_)
                );
                let err = if is_user {
                    BackendError::Semantic(e.to_string())
                } else {
                    map_storage_err(e)
                };
                RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed,
                    result: Err(err),
                }
            }
        }
    }

    /// Bolt shape for `ALTER FULLTEXT INDEX` (3.8; mirrors
    /// `run_drop_fulltext_index`).
    #[cfg(feature = "text-index")]
    async fn run_alter_fulltext_index(
        &self,
        afi: &namidb_query::parser::ast::AlterFulltextIndexClause,
        started: std::time::Instant,
    ) -> RunObservation {
        if let Some(err) = self.write_forbidden() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(err),
            };
        }
        let op = crate::authz::SchemaOp::AlterFulltextIndex {
            name: &afi.name.name,
            analyzer: afi.analyzer.map_or("", |analyzer| analyzer.as_str()),
        };
        if let Err(denied) = self
            .state
            .authz
            .check_schema(&self.principal(), &self.state.namespace, op)
            .await
        {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Forbidden(denied.to_string())),
            };
        }
        if let Some(reason) = self.state.writer_health.persistence_degraded_reason() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(persistence_degraded_error(&reason)),
            };
        }
        let Some(mut writer) = self.state.lock_writer_bounded(WriterLockKind::Bolt).await else {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(writer_busy_error()),
            };
        };
        let result = crate::apply_alter_fulltext_index(
            &mut writer,
            &self.state.snapshot,
            &self.state.namespace,
            afi,
        )
        .await;
        if let Err(e) = &result {
            // Reopen a fenced/poisoned session in place under the held lock
            // (no-op for user errors like a duplicate index name).
            crate::recovery::recover_writer_if_needed(
                &mut writer,
                &self.state.snapshot,
                &self.state.writer_health,
                &self.state.namespace,
                e,
            )
            .await;
        }
        drop(writer);
        if let Ok((_, namidb_storage::TextAnalyzerChange::Pending)) = &result {
            // Start the rebuild now rather than at the next maintenance tick.
            let _ = crate::maintenance::maybe_start_text_reanalysis(
                &self.state.compaction_scheduler,
                &self.state.writer,
                &self.state.snapshot,
                &self.state.writer_health,
                &self.state.namespace,
                None,
            );
        }
        let elapsed = started.elapsed();
        match result {
            Ok(_) => RunObservation {
                kind: Some(QueryKind::Write),
                elapsed,
                result: Ok(RunOutcome {
                    fields: vec![],
                    rows: vec![],
                    statement_type: StatementType::Schema,
                    counters: BTreeMap::new(),
                    retained: None,
                }),
            },
            Err(e) => {
                let is_user = matches!(
                    &e,
                    namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_)
                );
                let err = if is_user {
                    BackendError::Semantic(e.to_string())
                } else {
                    map_storage_err(e)
                };
                RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed,
                    result: Err(err),
                }
            }
        }
    }

    /// Bolt shape for `DROP CONSTRAINT` (3.6 fddl; mirrors
    /// `run_drop_fulltext_index`).
    async fn run_drop_constraint(
        &self,
        clause: &namidb_query::parser::ast::DropConstraintClause,
        started: std::time::Instant,
    ) -> RunObservation {
        if let Some(err) = self.write_forbidden() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(err),
            };
        }
        let (name, label, properties) = crate::drop_constraint::drop_target(clause);
        let op = crate::authz::SchemaOp::DropConstraint {
            name: name.as_deref(),
            label: label.as_deref(),
            properties: &properties,
        };
        if let Err(denied) = self
            .state
            .authz
            .check_schema(&self.principal(), &self.state.namespace, op)
            .await
        {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Forbidden(denied.to_string())),
            };
        }
        if let Some(reason) = self.state.writer_health.persistence_degraded_reason() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(persistence_degraded_error(&reason)),
            };
        }
        let Some(mut writer) = self.state.lock_writer_bounded(WriterLockKind::Bolt).await else {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(writer_busy_error()),
            };
        };
        let result = crate::drop_constraint::apply_drop_constraint(
            &mut writer,
            &self.state.snapshot,
            name.as_deref(),
            label.as_deref(),
            &properties,
            clause.if_exists,
        )
        .await;
        if let Err(e) = &result {
            crate::recovery::recover_writer_if_needed(
                &mut writer,
                &self.state.snapshot,
                &self.state.writer_health,
                &self.state.namespace,
                e,
            )
            .await;
        }
        drop(writer);
        let elapsed = started.elapsed();
        match result {
            Ok(_) => RunObservation {
                kind: Some(QueryKind::Write),
                elapsed,
                result: Ok(RunOutcome {
                    fields: vec![],
                    rows: vec![],
                    statement_type: StatementType::Schema,
                    counters: BTreeMap::new(),
                    retained: None,
                }),
            },
            Err(e) => {
                let is_user = matches!(
                    &e,
                    namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_)
                );
                let err = if is_user {
                    BackendError::Semantic(e.to_string())
                } else {
                    map_storage_err(e)
                };
                RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed,
                    result: Err(err),
                }
            }
        }
    }

    /// Bolt shape for `CREATE CONSTRAINT`/`CREATE INDEX` (always-on schema DDL).
    #[allow(clippy::too_many_arguments)]
    async fn run_create_property_ddl(
        &self,
        name: Option<&str>,
        label: &str,
        properties: &[String],
        unique: bool,
        relationship: bool,
        if_not_exists: bool,
        started: std::time::Instant,
    ) -> RunObservation {
        if let Some(err) = self.write_forbidden() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(err),
            };
        }
        let op = if unique {
            crate::authz::SchemaOp::CreateConstraint { label, properties }
        } else {
            crate::authz::SchemaOp::CreateIndex {
                label,
                property: &properties[0],
            }
        };
        if let Err(denied) = self
            .state
            .authz
            .check_schema(&self.principal(), &self.state.namespace, op)
            .await
        {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Forbidden(denied.to_string())),
            };
        }
        if let Some(reason) = self.state.writer_health.persistence_degraded_reason() {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(persistence_degraded_error(&reason)),
            };
        }
        // The type of an undeclared property is looked up before the writer
        // lock is taken, so writes keep flowing meanwhile (see
        // `create_index_off_lock` on the HTTP path).
        let hint = if unique || relationship || properties.len() != 1 {
            None
        } else {
            let pinned = self.state.snapshot.load();
            match namidb_storage::PropertyTypeHint::infer(&pinned, label, &properties[0]).await {
                Ok(hint) => Some(hint),
                Err(e) => {
                    return RunObservation {
                        kind: Some(QueryKind::Write),
                        elapsed: started.elapsed(),
                        result: Err(map_storage_err(e)),
                    }
                }
            }
        };
        let Some(mut writer) = self.state.lock_writer_bounded(WriterLockKind::Bolt).await else {
            return RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result: Err(writer_busy_error()),
            };
        };
        let hinted = match &hint {
            Some(hint) => Some(
                writer
                    .create_property_index_hinted(name, label, &properties[0], if_not_exists, hint)
                    .await,
            ),
            None => None,
        };
        let result = if let Some(Ok(namidb_storage::HintedDdlOutcome::Committed(version))) = hinted
        {
            self.state.snapshot.store(writer.owned_snapshot());
            Ok(version)
        } else if let Some(Err(e)) = hinted {
            Err(e)
        } else if relationship {
            crate::apply_create_relationship_index(
                &mut writer,
                &self.state.snapshot,
                name,
                label,
                &properties[0],
                if_not_exists,
            )
            .await
        } else if unique {
            crate::apply_create_constraint(
                &mut writer,
                &self.state.snapshot,
                name,
                label,
                properties,
                if_not_exists,
            )
            .await
        } else {
            crate::apply_create_index(
                &mut writer,
                &self.state.snapshot,
                name,
                label,
                &properties[0],
                if_not_exists,
            )
            .await
        };
        if let Err(e) = &result {
            crate::recovery::recover_writer_if_needed(
                &mut writer,
                &self.state.snapshot,
                &self.state.writer_health,
                &self.state.namespace,
                e,
            )
            .await;
        }
        drop(writer);
        let elapsed = started.elapsed();
        match result {
            Ok(_) => {
                // Materialize the new index on already-flushed SSTs now
                // instead of waiting for the periodic tick — same rationale
                // as the HTTP DDL path (item 38). The worker belongs to the
                // incarnation this view serves (review xConc-1).
                if let Some(owner) = self.build_owner() {
                    let _ = crate::maintenance::request_owned_compaction(
                        &self.state.compaction_scheduler,
                        crate::metrics::CompactionTrigger::Ddl,
                        &self.state.writer,
                        &self.state.snapshot,
                        &self.state.writer_health,
                        &self.state.namespace,
                        &self.state.metrics,
                        owner.as_deref(),
                    );
                }
                RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed,
                    result: Ok(RunOutcome {
                        fields: vec![],
                        rows: vec![],
                        statement_type: StatementType::Schema,
                        counters: BTreeMap::new(),
                        retained: None,
                    }),
                }
            }
            Err(e) => {
                let is_user = matches!(
                    &e,
                    namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_)
                );
                let err = if is_user {
                    BackendError::Semantic(e.to_string())
                } else {
                    map_storage_err(e)
                };
                RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed,
                    result: Err(err),
                }
            }
        }
    }

    /// Auto-commit query: parse, plan, and execute against the published
    /// snapshot (reads) or the writer lock (writes), timing the work for the
    /// metrics. Mirrors the HTTP `run_cypher`. The stopwatch stops at the end
    /// of execution, before the optional write-stall sleep, so backpressure is
    /// not counted as query latency.
    async fn run_query(
        &self,
        cypher: &str,
        params: Params,
        cancellation: &RunCancellation,
        timeouts: crate::bolt_timeout::BoltTimeouts,
        ticket: &std::sync::OnceLock<crate::replica_answer::ReadTicket>,
    ) -> RunObservation {
        let started = std::time::Instant::now();
        if cancellation.is_cancelled() {
            return disconnected_observation(started, None);
        }

        let parsed = match self.state.statement_cache.parse(cypher) {
            Ok(p) => p,
            Err(errs) => {
                let first = &errs[0];
                return RunObservation {
                    kind: None,
                    elapsed: started.elapsed(),
                    result: Err(BackendError::Syntax(format!(
                        "{} at {}",
                        first.message, first.span
                    ))),
                };
            }
        };
        // 3.6 c-replica: a read replica refuses schema DDL and batched write
        // transactions before anything runs, and admits reads against its
        // staleness bound.
        if let Some(link) = &self.state.replica {
            // 3.6 cf-replica (REP-8): writes by their clauses are refused
            // before the staleness check too.
            if crate::replica::refuses_before_plan(&parsed)
                || (crate::replica::refuse_writes_early()
                    && crate::replica::writes_syntactically(&parsed))
            {
                return RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed: started.elapsed(),
                    result: Err(crate::replica::Refusal::NotPrimary.into_bolt()),
                };
            }
            if let Err(refusal) = link.admit(None).await {
                return RunObservation {
                    kind: Some(QueryKind::Read),
                    elapsed: started.elapsed(),
                    result: Err(refusal.into_bolt()),
                };
            }
            let _ = ticket.set(link.ticket());
        }
        // 3.6 fcy: `CALL { … } IN TRANSACTIONS` runs batch by batch.
        if let Some(prepared) = crate::in_transactions::prepare(&parsed, &params) {
            return self
                .run_in_transactions(prepared, &params, cancellation, started, timeouts)
                .await;
        }
        // `CREATE VECTOR INDEX` is schema DDL: intercept before planning.
        #[cfg(feature = "vector-index")]
        if let Some(cvi) = parsed.as_create_vector_index() {
            return self.run_create_vector_index(cvi, started).await;
        }

        // `CREATE FULLTEXT INDEX` is schema DDL: intercept before planning.
        #[cfg(feature = "text-index")]
        if let Some(cfi) = parsed.as_create_fulltext_index() {
            return self.run_create_fulltext_index(cfi, started).await;
        }

        // `DROP VECTOR INDEX` is schema DDL: intercept before planning.
        #[cfg(feature = "vector-index")]
        if let Some(dvi) = parsed.as_drop_vector_index() {
            return self.run_drop_vector_index(dvi, started).await;
        }

        // `DROP INDEX` / `DROP FULLTEXT INDEX`: schema DDL, intercept pre-plan.
        #[cfg(feature = "text-index")]
        if let Some(dfi) = parsed.as_drop_fulltext_index() {
            return self.run_drop_fulltext_index(dfi, started).await;
        }

        // 3.8: `ALTER FULLTEXT INDEX`: schema DDL, intercept pre-plan.
        #[cfg(feature = "text-index")]
        if let Some(afi) = parsed.as_alter_fulltext_index() {
            return self.run_alter_fulltext_index(afi, started).await;
        }

        // `CREATE CONSTRAINT` / `CREATE INDEX`: schema DDL, intercept pre-plan.
        if let Some(c) = parsed.as_create_constraint() {
            let properties: Vec<String> = c.properties.iter().map(|p| p.name.clone()).collect();
            return self
                .run_create_property_ddl(
                    c.name.as_ref().map(|n| n.name.as_str()),
                    &c.label.name,
                    &properties,
                    true,
                    false,
                    c.if_not_exists,
                    started,
                )
                .await;
        }
        // 3.6 fddl: `DROP CONSTRAINT`: schema DDL, intercept pre-plan.
        if let Some(c) = parsed.as_drop_constraint() {
            return self.run_drop_constraint(c, started).await;
        }
        if let Some(c) = parsed.as_create_index() {
            let properties: Vec<String> = c.properties.iter().map(|p| p.name.clone()).collect();
            return self
                .run_create_property_ddl(
                    c.name.as_ref().map(|n| n.name.as_str()),
                    &c.label.name,
                    &properties,
                    false,
                    c.relationship,
                    c.if_not_exists,
                    started,
                )
                .await;
        }

        // `SHOW CONSTRAINTS` / `SHOW INDEXES`: schema introspection, answer from
        // the published manifest (a read; no writer lock).
        if let Some(c) = parsed.as_show_schema() {
            use namidb_query::parser::ast::ShowKind;
            let owned = self.state.snapshot.load();
            let manifest = &owned.manifest().manifest;
            let rows = match c.kind {
                ShowKind::Constraints => namidb_query::show_constraints_rows(&manifest.schema),
                ShowKind::Indexes => crate::show_indexes_rows_live(
                    manifest,
                    &self.state.compaction_scheduler,
                    &self.state.namespace,
                ),
            };
            return RunObservation {
                kind: Some(QueryKind::Read),
                elapsed: started.elapsed(),
                result: Ok(show_run_outcome(
                    rows,
                    match c.kind {
                        ShowKind::Constraints => namidb_query::show_schema_columns(),
                        ShowKind::Indexes => namidb_query::show_indexes_columns(),
                    },
                )),
            };
        }

        // Plan against the latest published snapshot — no writer lock.
        let owned = self.state.snapshot.load();
        let catalog = self.state.catalog_for(&owned.manifest().manifest);
        let plan = match self
            .state
            .statement_cache
            .plan_admitted(
                cypher,
                &parsed,
                owned.manifest().manifest.version,
                &catalog,
                &self.state.memory,
            )
            .await
            .map_err(map_plan_failure)
        {
            Ok(p) => p,
            Err(e) => {
                return RunObservation {
                    kind: None,
                    elapsed: started.elapsed(),
                    result: Err(e),
                };
            }
        };

        // Pre-execution authorization hook (RFC-015 Wave B): a policy may deny
        // before execution. NoOp by default. Mirrors the HTTP path so Bolt is
        // not a policy bypass.
        if let Some(err) = self.authz_denied(&plan).await {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(err),
            };
        }
        if cancellation.is_cancelled() {
            return disconnected_observation(
                started,
                Some(if plan.contains_write() {
                    QueryKind::Write
                } else {
                    QueryKind::Read
                }),
            );
        }

        if parsed.explain {
            let lines = crate::explain_plan_lines(&parsed, &plan, &owned, &catalog);
            let rows = lines
                .into_iter()
                .map(|line| {
                    namidb_query::Row::new().with("plan", namidb_query::RuntimeValue::String(line))
                })
                .collect();
            return RunObservation {
                kind: Some(QueryKind::Read),
                elapsed: started.elapsed(),
                result: Ok(RunOutcome {
                    fields: vec!["plan".into()],
                    rows,
                    statement_type: StatementType::Read,
                    counters: Default::default(),
                    retained: None,
                }),
            };
        }

        if plan.contains_write() {
            // 3.6 c-replica: a read replica has no writer.
            if self.state.replica.is_some() {
                return RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed: started.elapsed(),
                    result: Err(crate::replica::Refusal::NotPrimary.into_bolt()),
                };
            }
            // A read-only token may not write — reject before the writer lock.
            if let Some(err) = self.write_forbidden() {
                return RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed: started.elapsed(),
                    result: Err(err),
                };
            }
            if let Some(reason) = self.state.writer_health.persistence_degraded_reason() {
                return RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed: started.elapsed(),
                    result: Err(persistence_degraded_error(&reason)),
                };
            }
            // Writes still take the writer lock (single-writer invariant),
            // bounded so queued writes fail fast behind a stuck writer.
            // On success we refresh the snapshot cell so subsequent reads
            // see the just-committed records (RFC-021).
            // Owned (3.6 fw2): the apply below runs on a thread of its own.
            let writer_lock = self.state.lock_writer_owned_for_write(WriterLockKind::Bolt);
            tokio::pin!(writer_lock);
            let writer = tokio::select! {
                writer = &mut writer_lock => writer,
                _ = cancellation.cancelled() => {
                    return disconnected_observation(started, Some(QueryKind::Write));
                }
            };
            let Some(writer) = writer else {
                return RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed: started.elapsed(),
                    result: Err(writer_busy_error()),
                };
            };
            // 3.6 r3-write: on its way to the group until it registers or
            // fails.
            let arrival = self.state.group_commit.as_ref().map(|group| group.arrive());

            // 3.6 fmw: an eligible statement first executes against a fork
            // of the writer without holding it (see `concurrent_write`); the
            // writer is held again below either way. A disconnect raises the
            // statement's cancel flag and waits for it, as for the apply.
            let (prephase, params) = {
                let flag = namidb_storage::cancel::current_cancel_flag().unwrap_or_default();
                let prepare = namidb_storage::cancel::with_cancel_flag(
                    Arc::clone(&flag),
                    crate::concurrent_write::prepare(
                        writer,
                        (*plan).clone(),
                        params,
                        timeouts.write_deadline(),
                        &self.state.snapshot,
                        || self.state.memory.query_budget(),
                        || self.state.lock_writer_owned_for_write(WriterLockKind::Bolt),
                    ),
                );
                tokio::pin!(prepare);
                tokio::select! {
                    (prephase, _, params) = &mut prepare => (prephase, params),
                    _ = cancellation.cancelled() => {
                        flag.store(true, std::sync::atomic::Ordering::Release);
                        // Nothing is staged before the writer applies it:
                        // dropping the outcome releases any writer it holds.
                        drop(prepare.await);
                        return disconnected_observation(started, Some(QueryKind::Write));
                    }
                }
            };
            let (mut writer, prepared, budget, run_deadline) = match prephase {
                crate::concurrent_write::Prephase::Locked {
                    writer,
                    prepared,
                    budget,
                    deadline,
                } => (writer, prepared, budget, deadline),
                crate::concurrent_write::Prephase::Busy => {
                    return RunObservation {
                        kind: Some(QueryKind::Write),
                        elapsed: started.elapsed(),
                        result: Err(writer_busy_error()),
                    };
                }
                crate::concurrent_write::Prephase::Failed {
                    error, progress, ..
                } => {
                    return RunObservation {
                        kind: Some(QueryKind::Write),
                        elapsed: started.elapsed(),
                        result: Err(map_write_exec_err(
                            error,
                            Some(progress),
                            timeouts.write,
                            started.elapsed(),
                        )),
                    };
                }
            };

            // Applying a write only mutates the in-memory pending batch, so it
            // is cancellation-safe: on EOF drop the apply future, discard the
            // partial batch, and release the writer. The durability commit
            // below is deliberately NOT selected against cancellation — once
            // WAL/manifest publication starts it must run to a definite
            // outcome before this guard can be released.
            // RFC-034: under group commit, a statement failure or a client
            // disconnect rolls back ONLY this request's staged rows —
            // `discard_batch` would take earlier group members' rows with it.
            let group = self.state.group_commit.clone();
            // A group whose window has passed is committed now rather than
            // after this statement (3.6 fw2: the committer queues behind
            // statements for the lock).
            let inline_started = std::time::Instant::now();
            if let Some(group) = &group {
                crate::statement::commit_group_if_due(
                    group,
                    &mut writer,
                    &self.state.snapshot,
                    &self.state.writer_health,
                    &self.state.namespace,
                )
                .await;
            }
            // 3.6 r3-write (FIELD2-9): one deadline for every attempt of the
            // statement; the inline group commit above is not its time.
            let run_deadline = crate::concurrent_write::after_inline_commit(
                run_deadline,
                inline_started.elapsed(),
                timeouts.write,
            );
            let mark = group.as_ref().map(|_| writer.begin_staged_request());
            let discard_request = |writer: &mut namidb_storage::WriterSession| match mark {
                Some(mark) => writer.rollback_staged_request(mark),
                None => {
                    writer.discard_batch();
                }
            };
            // Working-memory budget (#203, from the optimistic phase above),
            // handed to the session with the returned rows so it lasts until
            // they are pulled.
            // 3.6 fw2: the apply runs off the runtime workers, so a long
            // statement cannot keep other connections (and `RETURN 1`) from
            // being polled. It owns the writer while it runs and hands it
            // back; a disconnect raises its cancel flag so it stops at its
            // next cooperative check. 3.6 review (SRV-4): an object-store
            // read in flight is not such a check, so after
            // `NAMIDB_BOLT_CANCEL_GRACE_MS` the apply drops its staging
            // future (the 3.5.5 behaviour, which `0` restores at once) and
            // hands the writer back for the rollback below: a stalled read
            // no longer keeps the writer pinned.
            let staged = {
                let flag = namidb_storage::cancel::current_cancel_flag().unwrap_or_default();
                let abandon = {
                    let cancellation = cancellation.clone();
                    async move {
                        cancellation.cancelled().await;
                        let grace = crate::statement::bolt_cancel_grace();
                        if !grace.is_zero() {
                            tokio::time::sleep(grace).await;
                        }
                    }
                };
                let apply = namidb_storage::cancel::with_cancel_flag(
                    Arc::clone(&flag),
                    crate::statement::run_write_off_runtime({
                        let budget = budget.clone();
                        let plan = plan.clone();
                        let deadline = run_deadline;
                        async move {
                            let stage = namidb_query::with_query_memory(
                                budget,
                                namidb_query::exec::concurrent::stage_write_prepared(
                                    prepared,
                                    &plan,
                                    &mut writer,
                                    &params,
                                    deadline,
                                ),
                            );
                            // Staging only mutates the in-memory pending
                            // batch, so dropping it part-way is safe: the
                            // caller rolls back this request's rows.
                            let result = tokio::select! {
                                biased;
                                result = stage => Some(result),
                                () = abandon => None,
                            };
                            (writer, result)
                        }
                    }),
                );
                tokio::pin!(apply);
                let (returned, result, left) = tokio::select! {
                    (returned, result) = &mut apply => (returned, result, false),
                    _ = cancellation.cancelled() => {
                        flag.store(true, std::sync::atomic::Ordering::Release);
                        let (returned, result) = apply.await;
                        (returned, result, true)
                    }
                };
                writer = returned;
                if left {
                    None
                } else {
                    result
                }
            };
            // How far a failed statement got, for its timeout message.
            let (staged, progress) = match staged {
                Some(Err((error, progress))) => (Some(Err(error)), Some(progress)),
                Some(Ok(outcome)) => (Some(Ok(outcome)), None),
                None => (None, None),
            };
            let outcome = match staged {
                Some(Ok(outcome)) => outcome,
                Some(Err(error)) => {
                    discard_request(&mut writer);
                    crate::recovery::recover_after_write_error(
                        &mut writer,
                        &self.state.snapshot,
                        &self.state.writer_health,
                        &self.state.namespace,
                        &error,
                    )
                    .await;
                    drop(writer);
                    return RunObservation {
                        kind: Some(QueryKind::Write),
                        elapsed: started.elapsed(),
                        result: Err(map_write_exec_err(
                            error,
                            progress,
                            timeouts.write,
                            started.elapsed(),
                        )),
                    };
                }
                None => {
                    discard_request(&mut writer);
                    drop(writer);
                    return disconnected_observation(started, Some(QueryKind::Write));
                }
            };

            if cancellation.is_cancelled() {
                discard_request(&mut writer);
                drop(writer);
                return disconnected_observation(started, Some(QueryKind::Write));
            }

            if let Some(group) = group {
                // Grouped durability: register while still holding the lock,
                // release, and await the group's single commit. Once
                // registered the rows belong to the group — a disconnect no
                // longer revokes them, mirroring the inline path's
                // non-cancellable commit tail.
                writer.commit_staged_request();
                let ack = group.register(&writer);
                drop(arrival);
                let stall = self.state.after_commit_backpressure(&writer);
                crate::statement::commit_group_if_due(
                    &group,
                    &mut writer,
                    &self.state.snapshot,
                    &self.state.writer_health,
                    &self.state.namespace,
                )
                .await;
                drop(writer);
                group.notify_committer();
                let acked = crate::bounded_group_ack(ack, timeouts.write_deadline()).await;
                let elapsed = started.elapsed();
                let result = match acked {
                    crate::GroupAck::Committed => {
                        Ok(retain_budget(write_run_outcome(&plan, outcome), budget))
                    }
                    crate::GroupAck::Shared(shared) => Err(map_exec_err_ref(shared.0.as_ref())),
                    crate::GroupAck::CoordinatorExited => Err(BackendError::Other(
                        "group commit coordinator exited".into(),
                    )),
                    crate::GroupAck::Indeterminate => {
                        Err(BackendError::Other(crate::GROUP_ACK_INDETERMINATE.into()))
                    }
                };
                if result.is_ok() {
                    if let Some(delay) = stall {
                        tokio::select! {
                            _ = tokio::time::sleep(delay) => {}
                            _ = cancellation.cancelled() => {
                                return disconnected_observation(
                                    started,
                                    Some(QueryKind::Write),
                                );
                            }
                        }
                    }
                }
                return RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed,
                    result,
                };
            }

            // Item 59: Bolt has no outer request timeout, so this was the one
            // path where a stalled store could produce a 24-minute ok write.
            // The deadline re-arms for the commit tail; commit_batch aborts
            // at its determinate boundaries only.
            match namidb_storage::cancel::with_deadline(
                timeouts.write_deadline(),
                writer.commit_batch(),
            )
            .await
            {
                Ok(_) => {
                    self.state.snapshot.store(writer.owned_snapshot());
                    // Soft write stall (RFC-027 P5): sample under the lock,
                    // release, then back off this request if L0 (or the
                    // memtable byte budget) is piling up.
                    let stall = self.state.after_commit_backpressure(&writer);
                    drop(writer);
                    let elapsed = started.elapsed();
                    if cancellation.is_cancelled() {
                        return disconnected_observation(started, Some(QueryKind::Write));
                    }
                    if let Some(delay) = stall {
                        tokio::select! {
                            _ = tokio::time::sleep(delay) => {}
                            _ = cancellation.cancelled() => {
                                return disconnected_observation(
                                    started,
                                    Some(QueryKind::Write),
                                );
                            }
                        }
                    }
                    RunObservation {
                        kind: Some(QueryKind::Write),
                        elapsed,
                        result: Ok(retain_budget(write_run_outcome(&plan, outcome), budget)),
                    }
                }
                Err(error) => {
                    writer.discard_batch();
                    // A fenced/poisoned session would fail every later write
                    // on both protocols; reopen it in place under the lock.
                    crate::recovery::recover_writer_if_needed(
                        &mut writer,
                        &self.state.snapshot,
                        &self.state.writer_health,
                        &self.state.namespace,
                        &error,
                    )
                    .await;
                    drop(writer);
                    RunObservation {
                        kind: Some(QueryKind::Write),
                        elapsed: started.elapsed(),
                        result: Err(map_storage_err(error)),
                    }
                }
            }
        } else {
            // Read path: borrow a short-lived `Snapshot` from the owned
            // snapshot; the Arc keeps the underlying memtable alive for
            // the duration of the query, no writer lock needed.
            // The RUN's one admission deadline (set in `run_observed`):
            // the slot and the execution headroom share it, and the read
            // timeout counts from the RUN's arrival.
            let request = crate::RequestAdmission::current_or_now(self.admission_window());
            // 3.8 W6: the window never outlasts half the RUN's own limit,
            // and a read admitted with almost nothing left is refused as
            // `[overloaded]` rather than timed out (`admit_read`).
            let admission = tokio::select! {
                admission = crate::admit_read(
                    &plan,
                    Some(crate::short_reads::statement_key(cypher)),
                    self.state.query_gate.as_ref(),
                    Some(&self.state.memory),
                    &request,
                    timeouts.query,
                    Some(&catalog),
                ) => admission,
                _ = cancellation.cancelled() => {
                    return disconnected_observation(started, Some(QueryKind::Read));
                }
            };
            // Shared with the isolated thread, so a RESET or a disconnect
            // releases the gates only once the query has really stopped.
            let admission = std::sync::Arc::new(match admission {
                Ok((admission, _admitted_at)) => admission,
                Err(crate::AdmissionRefused::Queue(gate)) => {
                    return RunObservation {
                        kind: Some(QueryKind::Read),
                        elapsed: started.elapsed(),
                        result: Err(admission_exhausted_error(gate)),
                    };
                }
                Err(crate::AdmissionRefused::Memory(pressure)) => {
                    return RunObservation {
                        kind: Some(QueryKind::Read),
                        elapsed: started.elapsed(),
                        result: Err(memory_pressure_error(pressure)),
                    };
                }
            });
            // 3.7 o-replica: a replica read that waited for its slot moves to
            // the snapshot published now (`replica_answer::newer_snapshot`).
            let (owned, plan) = match crate::replica_answer::newer_snapshot(
                self.state.replica.as_ref(),
                &self.state.snapshot,
                owned.manifest().manifest.version,
            ) {
                Some(newer) => {
                    let manifest = &newer.snapshot().manifest().manifest;
                    let catalog = self.state.catalog_for(manifest);
                    match self
                        .state
                        .statement_cache
                        .plan_admitted(
                            cypher,
                            &parsed,
                            manifest.version,
                            &catalog,
                            &self.state.memory,
                        )
                        .await
                    {
                        // A re-planned read is authorized again (see the
                        // HTTP `run_cypher`).
                        Ok(replanned)
                            if !replanned.contains_write()
                                && self.authz_denied(&replanned).await.is_none() =>
                        {
                            // The planned snapshot is let go at once.
                            drop(owned);
                            (newer.commit(), replanned)
                        }
                        _ => (owned, plan),
                    }
                }
                None => (owned, plan),
            };
            // Working-memory budget (#203). The finished rows are handed to
            // the session and streamed record by record on PULL; the budget
            // goes with them, so its shared-pool reservation keeps counting
            // the rows until the client has pulled or discarded them.
            let budget = self.state.memory.query_budget();
            // On a thread of its own, so this connection task keeps reading
            // the socket while the query runs: a RESET, GOODBYE or EOF
            // cancels `cancellation`, the select below drops `read`, and
            // dropping it cancels the query mid-operator.
            let plan = std::sync::Arc::new(plan);
            let hints = namidb_query::AutoIndexHints::new();
            let read =
                crate::isolate::run_read_isolated_until(request.query_deadline(timeouts.query), {
                    let plan = std::sync::Arc::clone(&plan);
                    let budget = budget.clone();
                    let deadline = request.query_deadline(timeouts.query);
                    let row_cap = self.state.query_row_cap();
                    let admission = std::sync::Arc::clone(&admission);
                    let hints = hints.clone();
                    let target = self.state.auto_index_target();
                    async move {
                        let _admission = admission;
                        let snap = owned.borrow();
                        let rows = namidb_query::with_auto_index_hints(
                            hints.clone(),
                            namidb_query::with_query_memory(
                                budget,
                                execute_with_limits(&plan, &snap, &params, deadline, row_cap),
                            ),
                        )
                        .await;
                        crate::auto_index::offer(&target, hints.take());
                        rows
                    }
                });
            tokio::pin!(read);
            let rows = tokio::select! {
                rows = &mut read => rows,
                _ = cancellation.cancelled() => {
                    return disconnected_observation(started, Some(QueryKind::Read));
                }
            };
            let elapsed = started.elapsed();
            RunObservation {
                kind: Some(QueryKind::Read),
                elapsed,
                result: rows
                    .map(|rows| retain_budget(read_run_outcome(&plan, rows), budget))
                    .map_err(map_exec_err),
            }
        }
    }

    /// 3.6 fcy: an auto-commit `CALL { … } IN TRANSACTIONS` statement (see
    /// [`crate::in_transactions`]): the driving query once as a read, then
    /// the body batch by batch through the shared write section.
    async fn run_in_transactions(
        &self,
        prepared: Result<crate::in_transactions::Prepared, String>,
        params: &Params,
        cancellation: &RunCancellation,
        started: std::time::Instant,
        timeouts: crate::bolt_timeout::BoltTimeouts,
    ) -> RunObservation {
        use crate::in_transactions as itx;
        let fail = |kind, error| RunObservation {
            kind,
            elapsed: started.elapsed(),
            result: Err(error),
        };
        let prepared = match prepared {
            Ok(p) => p,
            Err(msg) => return fail(None, BackendError::Semantic(msg)),
        };
        let write = Some(QueryKind::Write);
        if let Some(err) = self.write_forbidden() {
            return fail(write, err);
        }
        if let Some(reason) = self.state.writer_health.persistence_degraded_reason() {
            return fail(write, persistence_degraded_error(&reason));
        }
        let owned = self.state.snapshot.load();
        let catalog = self.state.catalog_for(&owned.manifest().manifest);
        let outer = match itx::outer_plan(&prepared, &catalog) {
            Ok(plan) => plan,
            Err(e) => return fail(None, BackendError::Semantic(e.message.clone())),
        };
        let (rows, _outer_budget) = match outer {
            Some(plan) => {
                if plan.contains_write() {
                    return fail(
                        None,
                        BackendError::Semantic(
                            "the clauses before CALL { … } IN TRANSACTIONS must not write; \
                             move the writes into the subquery"
                                .into(),
                        ),
                    );
                }
                if let Some(err) = self.authz_denied(&plan).await {
                    return fail(None, err);
                }
                let read = itx::OuterRead {
                    owned,
                    catalog: Some(Arc::clone(&catalog)),
                    gate: self.state.query_gate.as_ref(),
                    memory: &self.state.memory,
                    query_timeout: timeouts.query,
                };
                let outer_read = itx::read_outer(read, plan, params);
                tokio::pin!(outer_read);
                let result = tokio::select! {
                    result = &mut outer_read => result,
                    _ = cancellation.cancelled() => {
                        return disconnected_observation(started, write);
                    }
                };
                match result {
                    Ok(read) => read,
                    Err(itx::OuterError::Refused(crate::AdmissionRefused::Queue(gate))) => {
                        return fail(write, admission_exhausted_error(gate))
                    }
                    Err(itx::OuterError::Refused(crate::AdmissionRefused::Memory(pressure))) => {
                        return fail(write, memory_pressure_error(pressure))
                    }
                    Err(itx::OuterError::Exec(e)) => return fail(write, map_exec_err(e)),
                }
            }
            None => (itx::single_empty_row(), None),
        };
        let driven = match itx::drive(&prepared, rows, &catalog) {
            Ok(driven) => driven,
            Err(msg) => return fail(None, BackendError::Semantic(msg)),
        };
        if let Some(err) = self.authz_denied(driven.batch_plan()).await {
            return fail(None, err);
        }
        let batch_plan = driven.batch_plan().clone();
        let state = &self.state;
        let result = itx::run_batches(
            &prepared,
            driven,
            params,
            |plan, params| async move {
                // The shared write section: lock, stage, commit (grouped or
                // inline), recover; on its own task so a disconnect cannot
                // cut a commit in flight.
                let section = crate::spawn_write_section(crate::run_write_section(
                    state.clone(),
                    plan,
                    params,
                    None,
                    timeouts.write,
                ));
                match section.await {
                    Ok(crate::WriteSection::Done { result, stall, .. }) => {
                        if let Some(delay) = stall {
                            tokio::time::sleep(delay).await;
                        }
                        result.map_err(|f| map_exec_err_ref(f.as_exec()))
                    }
                    Ok(crate::WriteSection::Busy) => Err(writer_busy_error()),
                    Err(join_error) => Err(BackendError::Other(format!(
                        "write section task failed: {join_error}"
                    ))),
                }
            },
            |_| {
                if cancellation.is_cancelled() {
                    Err("the client disconnected")
                } else {
                    Ok(())
                }
            },
        )
        .await;
        match result {
            Ok(totals) => RunObservation {
                kind: write,
                elapsed: started.elapsed(),
                result: Ok(write_run_outcome(&batch_plan, totals.as_outcome())),
            },
            Err((totals, stop)) => {
                let progress = format!(
                    "CALL {{ … }} IN TRANSACTIONS stopped after {} committed batch(es) ({} rows)",
                    totals.batches, totals.rows
                );
                let error = match stop {
                    itx::Stop::Failed(e) => prefix_backend_error(e, &progress),
                    itx::Stop::Stopped(why) => BackendError::Other(format!("{progress}: {why}")),
                };
                fail(write, error)
            }
        }
    }

    /// In-transaction query: stage writes into the held transaction's writer
    /// (no commit) or read with the staged batch overlaid (RFC-026), timing the
    /// work for the metrics. Mirrors the auto-commit `run_query`.
    async fn run_query_in_tx(
        &self,
        cypher: &str,
        params: Params,
        cancellation: &RunCancellation,
    ) -> RunObservation {
        let started = std::time::Instant::now();
        if cancellation.is_cancelled() {
            return disconnected_observation(started, None);
        }

        let parsed = match self.state.statement_cache.parse(cypher) {
            Ok(p) => p,
            Err(errs) => {
                let first = &errs[0];
                return RunObservation {
                    kind: None,
                    elapsed: started.elapsed(),
                    result: Err(BackendError::Syntax(format!(
                        "{} at {}",
                        first.message, first.span
                    ))),
                };
            }
        };
        // 3.6 fcy: batches commit on their own, which an explicit
        // transaction cannot allow (Neo4j: implicit transactions only).
        if parsed.has_call_in_transactions() {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Unsupported(
                    "CALL { … } IN TRANSACTIONS can only run in an auto-commit (implicit) \
                     transaction"
                        .into(),
                )),
            };
        }
        // DDL commits immediately and cannot be rolled back, so it is
        // rejected inside an explicit transaction (auto-commit only).
        #[cfg(feature = "vector-index")]
        if parsed.as_create_vector_index().is_some() {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Unsupported(
                    "CREATE VECTOR INDEX cannot run inside a transaction".into(),
                )),
            };
        }
        #[cfg(feature = "text-index")]
        if parsed.as_create_fulltext_index().is_some() {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Unsupported(
                    "CREATE FULLTEXT INDEX cannot run inside a transaction".into(),
                )),
            };
        }
        #[cfg(feature = "vector-index")]
        if parsed.as_drop_vector_index().is_some() {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Unsupported(
                    "DROP VECTOR INDEX cannot run inside a transaction".into(),
                )),
            };
        }
        #[cfg(feature = "text-index")]
        if parsed.as_drop_fulltext_index().is_some() {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Unsupported(
                    "DROP INDEX cannot run inside a transaction".into(),
                )),
            };
        }
        #[cfg(feature = "text-index")]
        if parsed.as_alter_fulltext_index().is_some() {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Unsupported(
                    "ALTER FULLTEXT INDEX cannot run inside a transaction".into(),
                )),
            };
        }
        if parsed.as_drop_constraint().is_some() {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Unsupported(
                    "DROP CONSTRAINT cannot run inside a transaction".into(),
                )),
            };
        }
        if parsed.as_create_constraint().is_some() || parsed.as_create_index().is_some() {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(BackendError::Unsupported(
                    "CREATE CONSTRAINT / CREATE INDEX cannot run inside a transaction".into(),
                )),
            };
        }
        let owned = self.state.snapshot.load();
        let catalog = self.state.catalog_for(&owned.manifest().manifest);
        let plan = match self
            .state
            .statement_cache
            .plan_admitted(
                cypher,
                &parsed,
                owned.manifest().manifest.version,
                &catalog,
                &self.state.memory,
            )
            .await
            .map_err(map_plan_failure)
        {
            Ok(p) => p,
            Err(e) => {
                return RunObservation {
                    kind: None,
                    elapsed: started.elapsed(),
                    result: Err(e),
                };
            }
        };

        // Pre-execution authorization hook (RFC-015 Wave B); NoOp by default.
        if let Some(err) = self.authz_denied(&plan).await {
            return RunObservation {
                kind: None,
                elapsed: started.elapsed(),
                result: Err(err),
            };
        }
        if cancellation.is_cancelled() {
            return disconnected_observation(
                started,
                Some(if plan.contains_write() {
                    QueryKind::Write
                } else {
                    QueryKind::Read
                }),
            );
        }

        if plan.contains_write() {
            // A read-only token may not write, even inside an open transaction.
            if let Some(err) = self.write_forbidden() {
                return RunObservation {
                    kind: Some(QueryKind::Write),
                    elapsed: started.elapsed(),
                    result: Err(err),
                };
            }
            // Stage into the transaction's held writer; do NOT commit. The
            // RETURN rows are computed during the apply, so they stream now.
            let tx_lock = self.tx.lock();
            tokio::pin!(tx_lock);
            let mut slot = tokio::select! {
                slot = &mut tx_lock => slot,
                _ = cancellation.cancelled() => {
                    return disconnected_observation(started, Some(QueryKind::Write));
                }
            };
            match slot.as_ref() {
                Some(TxState::Write { .. }) => {}
                Some(TxState::Read { .. }) => {
                    // 3.6 cf-replica (REP-5): on a read replica the write
                    // belongs on the primary (a routing error drivers act
                    // on), not to a read transaction.
                    let result = if self.state.replica.is_some() {
                        Err(crate::replica::Refusal::NotPrimary.into_bolt())
                    } else {
                        Err(BackendError::AccessMode(
                            "writing in a read access mode transaction is not allowed".into(),
                        ))
                    };
                    return RunObservation {
                        kind: Some(QueryKind::Write),
                        elapsed: started.elapsed(),
                        result,
                    };
                }
                None => {
                    // A protocol-state error, not an executed query: keep it out
                    // of the latency histogram (kind None) like a parse/plan
                    // error. It still counts toward queries_total status=error.
                    return RunObservation {
                        kind: None,
                        elapsed: started.elapsed(),
                        result: Err(BackendError::Other("no open transaction".into())),
                    };
                }
            }
            // Retained with the buffered rows, as on the auto-commit path.
            let budget = self.state.memory.query_budget();
            let (deadline, limit) = self.tx_write_limits();
            // 3.6 c-bolt: the apply runs off the connection's task, owning the
            // transaction while it runs, so the connection keeps reading: a
            // RESET or EOF raises the cancel flag at once and the apply stops
            // at its next cooperative check (after the SRV-4 grace its
            // staging is dropped). Inline, a CPU-bound apply kept the writer
            // until it ended or hit its deadline.
            let home = TxHome::new(slot.take().expect("checked above"));
            let moves = crate::bolt_timeout::tx_statement_moves();
            let staged = {
                let flag = namidb_storage::cancel::current_cancel_flag().unwrap_or_default();
                let abandon = {
                    let cancellation = cancellation.clone();
                    async move {
                        cancellation.cancelled().await;
                        let grace = crate::statement::bolt_cancel_grace();
                        if moves && !grace.is_zero() {
                            tokio::time::sleep(grace).await;
                        }
                    }
                };
                let apply = namidb_storage::cancel::with_cancel_flag(
                    Arc::clone(&flag),
                    crate::bolt_timeout::run_tx_statement({
                        let budget = budget.clone();
                        let plan = plan.clone();
                        async move {
                            let mut home = home;
                            let result = {
                                let TxState::Write { writer, .. } = home.tx() else {
                                    unreachable!("a write transaction was taken");
                                };
                                let stage = namidb_query::with_query_memory(
                                    budget,
                                    execute_write_staged_reporting(
                                        &plan, writer, &params, deadline,
                                    ),
                                );
                                // Staging only mutates the in-memory pending
                                // batch, so dropping it part-way is safe: the
                                // caller discards the batch.
                                tokio::select! {
                                    biased;
                                    result = stage => Some(result),
                                    () = abandon => None,
                                }
                            };
                            (home, result)
                        }
                    }),
                );
                tokio::pin!(apply);
                let (home, result, left) = tokio::select! {
                    (home, result) = &mut apply => (home, result, false),
                    _ = cancellation.cancelled() => {
                        flag.store(true, std::sync::atomic::Ordering::Release);
                        let (home, result) = apply.await;
                        (home, result, true)
                    }
                };
                *slot = Some(home.reclaim());
                if left {
                    None
                } else {
                    result
                }
            };
            let Some(TxState::Write {
                writer,
                staged: tx_staged,
            }) = slot.as_mut()
            else {
                unreachable!("the write transaction was handed back");
            };
            let result = match staged {
                Some(Ok(outcome)) => {
                    *tx_staged = true;
                    Ok(retain_budget(write_run_outcome(&plan, outcome), budget))
                }
                Some(Err((e, progress))) => {
                    // A failed statement aborts the transaction. Drop whatever
                    // it (or an earlier statement) staged so a stray COMMIT
                    // cannot seal a partial write; the session moves to FAILED
                    // and the client must ROLLBACK / RESET.
                    writer.discard_batch();
                    Err(map_tx_write_exec_err(e, progress, limit, started.elapsed()))
                }
                None => {
                    writer.discard_batch();
                    *tx_staged = false;
                    Err(BackendError::Other(
                        "Bolt client disconnected or reset the session while RUN was executing"
                            .into(),
                    ))
                }
            };
            RunObservation {
                kind: Some(QueryKind::Write),
                elapsed: started.elapsed(),
                result,
            }
        } else {
            // Read against the transaction's own writer so the staged batch
            // is visible (RFC-026). The writer pins the committed state at
            // tx-begin (no commit happens mid-tx while we hold the lock) and
            // overlays everything statements 1..N-1 staged. A read access
            // mode transaction reads the snapshot it pinned at BEGIN.
            let tx_lock = self.tx.lock();
            tokio::pin!(tx_lock);
            let mut slot = tokio::select! {
                slot = &mut tx_lock => slot,
                _ = cancellation.cancelled() => {
                    return disconnected_observation(started, Some(QueryKind::Read));
                }
            };
            if slot.is_none() {
                // See the write branch: a no-open-transaction error is a
                // protocol-state error, not an executed query.
                return RunObservation {
                    kind: None,
                    elapsed: started.elapsed(),
                    result: Err(BackendError::Other("no open transaction".into())),
                };
            }
            let admission = tokio::select! {
                admission = crate::acquire_read_admission_for_statement(
                    &plan,
                    None,
                    self.state.query_gate.as_ref(),
                    None,
                    tokio::time::Instant::now() + self.admission_window(),
                    Some(&catalog),
                ) => admission.map_err(crate::AdmissionRefused::knob),
                _ = cancellation.cancelled() => {
                    return disconnected_observation(started, Some(QueryKind::Read));
                }
            };
            let _admission = match admission {
                Ok(admission) => admission,
                Err(gate) => {
                    return RunObservation {
                        kind: Some(QueryKind::Read),
                        elapsed: started.elapsed(),
                        result: Err(admission_exhausted_error(gate)),
                    };
                }
            };
            // Working-memory budget (#203). The finished rows are handed to
            // the session and streamed record by record on PULL; the budget
            // goes with them, so its shared-pool reservation keeps counting
            // the rows until the client has pulled or discarded them.
            let budget = self.state.memory.query_budget();
            // 3.6 c-bolt: the statement runs off the connection's task, owning
            // the transaction while it runs (see the write branch), so a
            // RESET or EOF stops it at once instead of after it ends.
            // `run_tx_statement` falls back to inline (with the worker's
            // other tasks handed to the rest of the runtime, as before) when
            // it does not move the statement.
            let home = TxHome::new(slot.take().expect("checked above"));
            let moves = crate::bolt_timeout::tx_statement_moves();
            let flag = namidb_storage::cancel::current_cancel_flag().unwrap_or_default();
            let read = namidb_storage::cancel::with_cancel_flag(
                Arc::clone(&flag),
                crate::bolt_timeout::run_tx_statement({
                    let budget = budget.clone();
                    let plan = plan.clone();
                    let deadline = self.tx_query_deadline();
                    let row_cap = self.state.query_row_cap();
                    let cancellation = cancellation.clone();
                    async move {
                        let mut home = home;
                        let rows = {
                            let snap = match home.tx() {
                                TxState::Write { writer, .. } => writer.overlay_snapshot(),
                                TxState::Read { snapshot } => snapshot.borrow(),
                            };
                            let read = namidb_query::with_query_memory(
                                budget,
                                execute_with_limits(&plan, &snap, &params, deadline, row_cap),
                            );
                            let read = async move {
                                if moves {
                                    read.await
                                } else {
                                    crate::isolate::run_inline_unblocking(read).await
                                }
                            };
                            tokio::select! {
                                biased;
                                rows = read => Some(rows),
                                () = cancellation.cancelled() => None,
                            }
                        };
                        (home, rows)
                    }
                }),
            );
            tokio::pin!(read);
            let (home, rows) = tokio::select! {
                out = &mut read => out,
                _ = cancellation.cancelled() => {
                    flag.store(true, std::sync::atomic::Ordering::Release);
                    read.await
                }
            };
            *slot = Some(home.reclaim());
            drop(slot);
            let Some(rows) = rows.filter(|_| !cancellation.is_cancelled()) else {
                return disconnected_observation(started, Some(QueryKind::Read));
            };
            let elapsed = started.elapsed();
            RunObservation {
                kind: Some(QueryKind::Read),
                elapsed,
                result: rows
                    .map(|rows| retain_budget(read_run_outcome(&plan, rows), budget))
                    .map_err(map_exec_err),
            }
        }
    }

    async fn run_observed(
        &self,
        cypher: &str,
        params: Params,
        cancellation: RunCancellation,
        timeouts: crate::bolt_timeout::BoltTimeouts,
    ) -> std::result::Result<RunOutcome, BackendError> {
        let admission_started = std::time::Instant::now();
        // An auto-commit RUN holds nothing yet, so it may wait in line for
        // memory headroom; RESET or a disconnect ends the wait.
        let request = self.take_run_admission();
        let admitted = tokio::select! {
            admitted = request.scope(self.state.memory.admit_query_until(Some(request.deadline))) => admitted,
            _ = cancellation.cancelled() => {
                let obs = disconnected_observation(admission_started, None);
                self.state.metrics.observe_query(
                    Protocol::Bolt,
                    None,
                    false,
                    obs.elapsed,
                    cypher,
                );
                return obs.result;
            }
        };
        if let Err(pressure) = admitted {
            let error = memory_pressure_error(pressure);
            self.state.metrics.observe_query(
                Protocol::Bolt,
                None,
                false,
                admission_started.elapsed(),
                cypher,
            );
            return Err(error);
        }

        // Memgraph-style schema introspection (gdotv and other Bolt GUIs)
        // bypasses the Cypher parser. It is a short metadata probe and does
        // not acquire the writer. Admission deliberately precedes it so this
        // parser bypass cannot evade process-wide memory pressure.
        {
            let owned = self.state.snapshot.load();
            let snap = owned.borrow();
            if let Some(result) = crate::introspect::try_introspect(cypher, &snap).await {
                return result;
            }
        }

        let _in_flight = self.state.metrics.track_in_flight();
        let registered = self.state.metrics.queries().register(
            crate::metrics::Protocol::Bolt,
            &self.state.namespace,
            cypher,
        );
        // 3.6 gate r3 (v3-F2): what a replica read was admitted against.
        let ticket = std::sync::OnceLock::new();
        let repin = crate::replica_answer::RepinSlot::default();
        let mut obs = registered
            .scope(namidb_storage::cancel::with_cancel_flag(
                registered.cancel_flag(),
                // 3.6 c-int2: boxed, so the RUN future (and every caller's
                // frame that moves it) stays a pointer, not the whole statement
                // state: the merged 3.6 statement path overflowed a 2 MiB stack.
                // 3.7 o-replica: with the slot a replica read records the
                // snapshot it moves to once it has its read slot.
                request.scope(repin.scope(Box::pin(self.run_query(
                    cypher,
                    params,
                    &cancellation,
                    timeouts,
                    &ticket,
                )))),
            ))
            .await;
        let trace = registered.trace();
        drop(registered);
        if let (Some(link), Some(ticket)) = (&self.state.replica, ticket.get()) {
            let ticket = repin.ticket(ticket);
            obs.result = crate::replica_answer::answer_bolt(obs.result, link, &ticket);
        }
        self.state.metrics.observe_query_traced(
            Protocol::Bolt,
            obs.kind,
            obs.result.is_ok(),
            obs.elapsed,
            cypher,
            Some(&trace),
        );
        obs.result
    }

    async fn run_in_tx_observed(
        &self,
        cypher: &str,
        params: Params,
        cancellation: RunCancellation,
    ) -> std::result::Result<RunOutcome, BackendError> {
        let admission_started = std::time::Instant::now();
        // Checked once, never waited for: a write transaction holds the
        // single writer across its statements, and memory it staged cannot
        // drop before COMMIT, so waiting here would stall every other writer
        // only to fail the same way.
        if let Err(pressure) = self.state.memory.admit_query().await {
            let error = memory_pressure_error(pressure);
            self.state.metrics.observe_query(
                Protocol::Bolt,
                None,
                false,
                admission_started.elapsed(),
                cypher,
            );
            return Err(error);
        }

        // Introspection stays on the published schema snapshot; data reads
        // below use the transaction overlay. Keep admission ahead of this
        // parser bypass for the same reason as the auto-commit path.
        {
            let owned = self.state.snapshot.load();
            let snap = owned.borrow();
            if let Some(result) = crate::introspect::try_introspect(cypher, &snap).await {
                return result;
            }
        }

        let _in_flight = self.state.metrics.track_in_flight();
        let registered = self.state.metrics.queries().register(
            crate::metrics::Protocol::Bolt,
            &self.state.namespace,
            cypher,
        );
        let obs = namidb_storage::cancel::with_cancel_flag(
            registered.cancel_flag(),
            // 3.6 c-int2: boxed, as the auto-commit RUN.
            Box::pin(self.run_query_in_tx(cypher, params, &cancellation)),
        )
        .await;
        let trace = registered.trace();
        drop(registered);
        self.state.metrics.observe_query_traced(
            Protocol::Bolt,
            obs.kind,
            obs.result.is_ok(),
            obs.elapsed,
            cypher,
            Some(&trace),
        );
        obs.result
    }
}

#[async_trait]
impl Backend for ServerBackend {
    async fn admit_request_decode(
        &self,
        wire_bytes: usize,
    ) -> std::result::Result<Option<Box<dyn DecodeAdmissionGuard>>, BackendError> {
        let projected = MessageMemoryBudget::estimated_bytes_for_wire(wire_bytes);
        // Outside an explicit transaction the message may wait in line for
        // headroom, and the RUN it carries inherits the same deadline.
        // Inside one (or while a statement of this connection is still
        // running) it is checked once: an open write transaction holds the
        // single writer.
        let in_tx = self
            .tx
            .try_lock()
            .map(|slot| slot.is_some())
            .unwrap_or(true);
        let mut request =
            (!in_tx).then(|| crate::RequestAdmission::starting_now(self.admission_window()));
        let reservation = self
            .state
            .memory
            .reserve_query_headroom_until(projected, request.map(|r| r.deadline))
            .await
            .map_err(memory_pressure_error)?;
        if let Some(request) = request.as_mut() {
            request.idle_grant = reservation.holds_idle_grant();
        }
        *self
            .pending_admission
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = request;
        Ok(Some(Box::new(reservation)))
    }

    async fn run(
        &self,
        cypher: &str,
        params: Params,
    ) -> std::result::Result<RunOutcome, BackendError> {
        self.run_observed(
            cypher,
            params,
            RunCancellation::new(),
            self.server_timeouts(),
        )
        .await
    }

    async fn run_with_cancellation(
        &self,
        cypher: &str,
        params: Params,
        cancellation: RunCancellation,
    ) -> std::result::Result<RunOutcome, BackendError> {
        self.run_observed(cypher, params, cancellation, self.server_timeouts())
            .await
    }

    // 3.6 c-bolt: the RUN's `tx_timeout`, clamped like HTTP `timeout_ms`.
    async fn run_with_config(
        &self,
        _db: Option<&str>,
        cypher: &str,
        params: Params,
        cancellation: RunCancellation,
        config: &TxConfig,
    ) -> std::result::Result<RunOutcome, BackendError> {
        let timeouts = crate::bolt_timeout::BoltTimeouts::resolve(
            config,
            self.state.write_timeout,
            self.state.query_timeout,
        );
        self.run_observed(cypher, params, cancellation, timeouts)
            .await
    }

    // 3.6 c-bolt: a BEGIN `tx_timeout` below the per-statement timeout
    // becomes the whole transaction's budget: its statements run under its
    // deadline, COMMIT refuses once it has passed, and the session rolls back
    // at it. A larger one grants no budget (3.5.5 limits; PCSB-2).
    async fn begin_tx_with_config(
        &self,
        db: Option<&str>,
        read_only: bool,
        config: &TxConfig,
    ) -> std::result::Result<Option<std::time::Duration>, BackendError> {
        // 3.6 cf-replica (REP-5): a write BEGIN a replica serves as a read
        // transaction is one, budget included (the read ceiling).
        let read_only = read_only
            || self
                .state
                .replica
                .as_ref()
                .is_some_and(|link| link.settings.write_begin_as_read);
        self.begin_tx_on_mode(db, read_only).await?;
        let budget = crate::bolt_timeout::tx_budget(
            config,
            read_only,
            self.state.write_timeout,
            self.state.query_timeout,
        );
        // From when the transaction opened (after any writer wait), as the
        // session counts it.
        self.set_tx_budget(budget);
        Ok(budget)
    }

    async fn logoff(&self) {
        // Clear the per-connection identity so a subsequent request on this
        // connection cannot reuse the logged-off principal. Without auth
        // re-established it falls back to anonymous (open mode) or is rejected
        // at the next write/authz gate. (The Authenticator trait documents
        // that an embedder binding identity out-of-band should reset it here.)
        *self.principal.lock().expect("bolt principal lock poisoned") = None;
    }

    async fn begin_tx(&self) -> std::result::Result<(), BackendError> {
        // 3.6 c-replica: a write-mode transaction needs the writer, which a
        // read replica does not have (unless told to serve it as a read).
        if let Some(link) = &self.state.replica {
            if link.settings.write_begin_as_read {
                return self.begin_tx_on_mode(None, true).await;
            }
            return Err(crate::replica::Refusal::NotPrimary.into_bolt());
        }
        let mut slot = self.tx.lock().await;
        if slot.is_some() {
            return Err(BackendError::Other("a transaction is already open".into()));
        }
        // BEGIN admits a new unit of work before it queues for (and then pins)
        // the global writer. COMMIT and ROLLBACK intentionally remain
        // available under pressure so an already-open transaction can always
        // release the lock and its staged memory.
        if let Err(pressure) = self.state.memory.admit_query().await {
            return Err(memory_pressure_error(pressure));
        }
        // A transaction exists to write; reject it up front while local
        // persistence is degraded instead of letting it pin the writer
        // mutex on a namespace whose memtable cannot drain.
        if let Some(reason) = self.state.writer_health.persistence_degraded_reason() {
            return Err(persistence_degraded_error(&reason));
        }
        // Take the global writer lock for the whole transaction, bounded so
        // a BEGIN queued behind a stuck/long transaction fails fast instead
        // of pinning the connection. Held across RUNs (and client
        // think-time) until COMMIT/ROLLBACK — see TxState. Since it exists
        // to write, it waits for memtable and L0 room first, like
        // any data write: an explicit transaction admitted past the L0 hard
        // bound would add L0 SSTs the bound exists to stop.
        //
        // BEGIN registers no query: the admission wait's `Parked` guard then
        // brings a `Foreground` of its own, so a waiting BEGIN neither counts
        // nor cancels another running statement's count (review finding
        // rW45-3).
        let writer = self
            .state
            .lock_writer_owned_for_write(WriterLockKind::BoltTransaction)
            .await;
        let Some(writer) = writer else {
            return Err(writer_busy_error());
        };
        // Grouped auto-commit writes may have staged rows and released the
        // lock while the committer waits out its window. This transaction's
        // COMMIT would make them durable without answering their waiters,
        // and its ROLLBACK (or a failed statement) would discard them, so
        // commit and settle them before the transaction stages anything.
        let mut writer = writer;
        if let Some(group) = &self.state.group_commit {
            if let Err(shared) = crate::commit_group_locked(
                group,
                &mut writer,
                &self.state.snapshot,
                &self.state.writer_health,
                &self.state.namespace,
            )
            .await
            {
                return Err(map_exec_err_ref(shared.0.as_ref()));
            }
        }
        *slot = Some(TxState::Write {
            writer,
            staged: false,
        });
        Ok(())
    }

    async fn begin_tx_on_mode(
        &self,
        _db: Option<&str>,
        read_only: bool,
    ) -> std::result::Result<(), BackendError> {
        if !read_only {
            return self.begin_tx().await;
        }
        let mut slot = self.tx.lock().await;
        if slot.is_some() {
            return Err(BackendError::Other("a transaction is already open".into()));
        }
        if let Err(pressure) = self.state.memory.admit_query().await {
            return Err(memory_pressure_error(pressure));
        }
        // 3.6 c-replica: the transaction reads one snapshot; it must be
        // within the staleness bound when it is taken.
        if let Some(link) = &self.state.replica {
            if let Err(refusal) = link.admit(None).await {
                return Err(refusal.into_bolt());
            }
        }
        *slot = Some(TxState::Read {
            snapshot: self.state.snapshot.load(),
        });
        Ok(())
    }

    async fn run_in_tx(
        &self,
        cypher: &str,
        params: Params,
    ) -> std::result::Result<RunOutcome, BackendError> {
        self.run_in_tx_observed(cypher, params, RunCancellation::new())
            .await
    }

    async fn run_in_tx_with_cancellation(
        &self,
        cypher: &str,
        params: Params,
        cancellation: RunCancellation,
    ) -> std::result::Result<RunOutcome, BackendError> {
        self.run_in_tx_observed(cypher, params, cancellation).await
    }

    async fn commit_tx(&self) -> std::result::Result<(), BackendError> {
        let mut slot = self.tx.lock().await;
        let tx = slot
            .take()
            .ok_or_else(|| BackendError::Other("no open transaction".into()))?;
        let budget = self.tx_budget();
        self.set_tx_budget(None);
        // 3.6 c-bolt: a transaction past its `tx_timeout` is over; nothing
        // of it is committed (the session normally rolls it back first).
        if let Some((deadline, budget)) = budget {
            if std::time::Instant::now() >= deadline {
                if let TxState::Write { mut writer, .. } = tx {
                    writer.discard_batch();
                }
                crate::bolt_timeout::note_expired_at_commit();
                return Err(BackendError::Timeout(format!(
                    "the transaction exceeded its timeout of {} ms (tx_timeout) and was rolled \
                     back; nothing it ran was committed",
                    budget.as_millis()
                )));
            }
        }
        // A read transaction has nothing to commit; dropping it unpins the
        // snapshot.
        let TxState::Write { mut writer, .. } = tx else {
            return Ok(());
        };
        // One manifest CAS makes the whole transaction durable; then
        // republish so reads see it. Dropping `writer` releases the lock.
        match namidb_storage::cancel::with_deadline(
            self.state.write_deadline(),
            writer.commit_batch(),
        )
        .await
        {
            Ok(_) => {
                self.state.snapshot.store(writer.owned_snapshot());
                Ok(())
            }
            Err(e) => {
                // The COMMIT failed, so the transaction is over: drop the
                // staged batch (we have already `take()`n the tx slot, so a
                // later ROLLBACK/RESET can no longer reach it, and nothing is
                // durable until the manifest CAS lands) so the aborted writes
                // can never be sealed by the next unrelated commit — then
                // reopen a fenced/poisoned session in place while we still
                // hold the writer lock.
                writer.discard_batch();
                crate::recovery::recover_writer_if_needed(
                    &mut writer,
                    &self.state.snapshot,
                    &self.state.writer_health,
                    &self.state.namespace,
                    &e,
                )
                .await;
                Err(map_storage_err(e))
            }
        }
    }

    async fn rollback_tx(&self) -> std::result::Result<(), BackendError> {
        let mut slot = self.tx.lock().await;
        self.set_tx_budget(None);
        if let Some(TxState::Write { mut writer, .. }) = slot.take() {
            // Always discard: a statement that failed before `staged` was set
            // can still have left mutations in the pending batch. Discarding
            // an empty batch is a no-op. Dropping `writer` releases the lock.
            writer.discard_batch();
        }
        Ok(())
    }

    async fn current_bookmark(&self) -> Option<String> {
        Some(crate::version_token::bookmark_for(
            &self.state.namespace,
            self.state.snapshot.manifest_version(),
        ))
    }

    // 3.6 p2: read after the auto-commit statement returned, so at or
    // above the version that made its writes durable (both commit paths
    // publish the snapshot before they answer).
    async fn auto_commit_bookmark(&self, _db: Option<&str>) -> Option<String> {
        crate::version_token::auto_commit_bookmark_for(
            &self.state.namespace,
            self.state.snapshot.manifest_version(),
        )
    }

    // 3.6 p2: a primary is always at its own head, so nothing waits.
    async fn await_version(
        &self,
        _db: Option<&str>,
        bookmarks: &[namidb_bolt::Bookmark],
    ) -> std::result::Result<(), BackendError> {
        // 3.6 c-replica: a replica waits (bounded) for the bookmarked
        // version.
        if let Some(link) = &self.state.replica {
            return link
                .admit_bookmarks(bookmarks)
                .await
                .map_err(crate::replica::Refusal::into_bolt);
        }
        // 3.6 c-write (SRV-8): unless its writer claim is still pending.
        crate::version_token::await_bookmarks(
            &self.state.namespace,
            bookmarks,
            &self.state.snapshot,
        )
        .await;
        Ok(())
    }

    // 3.6 cf-replica (REP-8)
    async fn refuse_before_bookmark_wait(
        &self,
        _db: Option<&str>,
        read_only: bool,
        cypher: Option<&str>,
    ) -> Option<BackendError> {
        let link = self.state.replica.as_ref()?;
        if !crate::replica::refuse_writes_early() {
            return None;
        }
        let writes = match cypher {
            Some(cypher) => crate::replica::refuses_statement_early(cypher),
            None => !read_only && !link.settings.write_begin_as_read,
        };
        writes.then(|| crate::replica::Refusal::NotPrimary.into_bolt())
    }

    // 3.6 cf-replica (REP-4)
    fn route_writers(&self) -> Option<Vec<String>> {
        let link = self.state.replica.as_ref()?;
        crate::replica::route_writers(&link.settings)
    }
}

fn classify_write(o: &namidb_query::WriteOutcome) -> StatementType {
    let any_read = !o.rows.is_empty();
    let any_write = o.nodes_created > 0
        || o.nodes_deleted > 0
        || o.edges_created > 0
        || o.edges_deleted > 0
        || o.properties_set > 0;
    match (any_read, any_write) {
        (true, true) => StatementType::ReadWrite,
        (false, true) => StatementType::Write,
        (true, false) => StatementType::Read,
        (false, false) => StatementType::Write,
    }
}

/// Bolt is positional: the driver zips `fields` with each record's values.
/// The session emits values by field-name lookup, so ordering this list to
/// match the `RETURN` clause reorders the values with it.
fn field_list(plan: &namidb_query::LogicalPlan, rows: &[namidb_query::Row]) -> Vec<String> {
    namidb_query::result_columns(plan, rows)
}

/// Build the Bolt `RunOutcome` for a write statement (auto-commit or staged
/// in a transaction): the result rows plus the update counters.
fn write_run_outcome(plan: &namidb_query::LogicalPlan, outcome: WriteOutcome) -> RunOutcome {
    let stype = classify_write(&outcome);
    let fields = field_list(plan, &outcome.rows);
    let mut counters = std::collections::BTreeMap::new();
    counters.insert("nodes-created".into(), outcome.nodes_created as i64);
    counters.insert("nodes-deleted".into(), outcome.nodes_deleted as i64);
    counters.insert("relationships-created".into(), outcome.edges_created as i64);
    counters.insert("relationships-deleted".into(), outcome.edges_deleted as i64);
    counters.insert("properties-set".into(), outcome.properties_set as i64);
    RunOutcome {
        fields,
        rows: outcome.rows,
        statement_type: stype,
        counters,
        retained: None,
    }
}

/// Hand a statement's working-memory budget (#203) to the session with its
/// rows. The session buffers the rows until the client pulls them and drops
/// the budget with the last of them, so the budget's reservation in the
/// shared query-memory pool covers buffered results too: many sessions
/// holding unpulled results cannot together exceed the process ceiling.
fn retain_budget(
    mut outcome: RunOutcome,
    budget: Option<Arc<namidb_query::QueryMemoryBudget>>,
) -> RunOutcome {
    outcome.retained =
        budget.map(|budget| Box::new(budget) as Box<dyn std::any::Any + Send + Sync>);
    outcome
}

/// Build the Bolt `RunOutcome` for a read statement.
fn read_run_outcome(plan: &namidb_query::LogicalPlan, rows: Vec<Row>) -> RunOutcome {
    let fields = field_list(plan, &rows);
    RunOutcome {
        fields,
        rows,
        statement_type: StatementType::Read,
        counters: Default::default(),
        retained: None,
    }
}

/// Build the Bolt `RunOutcome` for a `SHOW CONSTRAINTS`/`SHOW INDEXES` result.
/// The session emits each row's values by looking them up by field name, so the
/// canonical SHOW column order is used as the field list (and is surfaced even
/// when there are no rows).
fn show_run_outcome(rows: Vec<Row>, fields: Vec<String>) -> RunOutcome {
    RunOutcome {
        fields,
        rows,
        statement_type: StatementType::Read,
        counters: Default::default(),
        retained: None,
    }
}

/// Map a storage commit failure to a Bolt error. A failed manifest CAS
/// fences/poisons the `WriterSession` (its contract is "drop and reopen");
/// the commit paths run [`crate::recovery::recover_writer_if_needed`] before
/// returning, so the client sees a retryable storage error and the retry
/// lands on a reopened session.
fn map_storage_err(e: namidb_storage::Error) -> BackendError {
    // 3.6 S1: except a commit whose outcome is unknown: it may already be
    // durable, so it must not carry the class drivers retry automatically.
    if e.is_commit_outcome_unknown() {
        return BackendError::Other(format!("{e}"));
    }
    BackendError::Storage(format!("{e}"))
}

/// 3.8: a statement that was not planned: the planner's error, or the
/// planning admission's refusal.
fn map_plan_failure(failure: crate::statement_cache::PlanFailure) -> BackendError {
    match failure {
        crate::statement_cache::PlanFailure::Lower(e) => map_lower_err(e),
        crate::statement_cache::PlanFailure::Refused(refusal) => refusal.into_bolt(),
    }
}

fn map_lower_err(e: LowerError) -> BackendError {
    use namidb_query::LowerErrorKind;
    match e.kind {
        LowerErrorKind::UnsupportedFeature => BackendError::Unsupported(e.message),
        // The plan alone is past the query memory budget (deterministic).
        LowerErrorKind::PlanMemoryLimit => BackendError::ResourceLimit(e.message),
        _ => BackendError::Semantic(e.message),
    }
}

/// `e` with `prefix` in front of its message, same error class (3.6 fcy).
fn prefix_backend_error(e: BackendError, prefix: &str) -> BackendError {
    let p = |m: String| format!("{prefix}: {m}");
    match e {
        BackendError::Syntax(m) => BackendError::Syntax(p(m)),
        BackendError::Semantic(m) => BackendError::Semantic(p(m)),
        BackendError::Unsupported(m) => BackendError::Unsupported(p(m)),
        BackendError::Eval(m) => BackendError::Eval(p(m)),
        BackendError::Storage(m) => BackendError::Storage(p(m)),
        BackendError::Constraint(m) => BackendError::Constraint(p(m)),
        BackendError::Forbidden(m) => BackendError::Forbidden(p(m)),
        BackendError::AccessMode(m) => BackendError::AccessMode(p(m)),
        BackendError::Timeout(m) => BackendError::Timeout(p(m)),
        BackendError::ResourceLimit(m) => BackendError::ResourceLimit(p(m)),
        BackendError::Cancelled(m) => BackendError::Cancelled(p(m)),
        BackendError::Other(m) => BackendError::Other(p(m)),
        #[allow(unreachable_patterns)]
        other => other,
    }
}

fn map_exec_err(e: ExecError) -> BackendError {
    map_exec_err_ref(&e)
}

/// [`map_exec_err`] for an auto-commit write that stopped: a timeout says
/// how far the statement got and that none of it was committed (3.6 fw2),
/// with its limit and how long it ran, as the HTTP 504 does (3.6 c-bolt).
fn map_write_exec_err(
    e: ExecError,
    progress: Option<namidb_query::WriteProgress>,
    limit: std::time::Duration,
    elapsed: std::time::Duration,
) -> BackendError {
    match (&e, progress) {
        (ExecError::Timeout | ExecError::Storage(namidb_storage::Error::Timeout), Some(p)) => {
            BackendError::Timeout(crate::bolt_timeout::write_timeout_message(
                &p, limit, elapsed, false,
            ))
        }
        _ => map_exec_err(e),
    }
}

/// [`map_write_exec_err`] for a write statement inside an explicit
/// transaction (3.6 c-bolt): the transaction is rolled back with it.
fn map_tx_write_exec_err(
    e: ExecError,
    progress: namidb_query::WriteProgress,
    limit: std::time::Duration,
    elapsed: std::time::Duration,
) -> BackendError {
    match &e {
        ExecError::Timeout | ExecError::Storage(namidb_storage::Error::Timeout) => {
            BackendError::Timeout(crate::bolt_timeout::write_timeout_message(
                &progress, limit, elapsed, true,
            ))
        }
        _ => map_exec_err(e),
    }
}

/// [`map_exec_err`] over a borrowed error — group commit hands every waiter
/// the same `Arc`'d failure, which cannot be moved out.
pub(crate) fn map_exec_err_ref(e: &ExecError) -> BackendError {
    // A deliberately-unsupported feature surfaces as the typed
    // `BackendError::Unsupported` (Neo.ClientError.Statement.NotSupported),
    // not a generic eval/storage bucket — so a driver can tell "not
    // implemented" from a genuine internal bug. This is the exec-side twin
    // of `map_lower_err`'s UnsupportedFeature arm.
    if e.is_unsupported() {
        return BackendError::Unsupported(e.to_string());
    }
    match e {
        // A constraint violation has its own Neo4j error class so drivers
        // can distinguish it from an ordinary evaluation error.
        ExecError::Constraint(m) => BackendError::Constraint(m.clone()),
        // A structural runtime mismatch stays an argument error on Bolt.
        ExecError::Runtime(m) if m != crate::GROUP_ROWS_DROPPED => {
            BackendError::Eval(format!("runtime: {m}"))
        }
        // 3.8 W6: everything else follows the refusal contract, the same
        // codes as HTTP (`crate::refusal::CONTRACT`): deterministic budgets
        // are ClientError classes drivers do not retry (row cap, memory
        // budget, search caps, `[query_too_expensive]`,
        // `[search_workspace_capacity]`); a deadline is TransactionTimedOut,
        // unless it passed in a queue (`[overloaded]`) or on a running
        // warm-up build (`[warming]`); only conditions a retry can outlast
        // keep the TransientError class, with `retry after N ms`; a commit
        // whose outcome is unknown, corruption, an invariant or an index
        // larger than its cache are DatabaseError.
        _ => crate::refusal::exec_refusal(e, &crate::refusal::ExecContext::current()).into_bolt(),
    }
}

/// Bolt `Custom` authenticator backed by the server's token set. On a
/// successful LOGON it records the resolved [`Principal`] into the
/// per-connection cell the paired [`ServerBackend`] reads to gate writes — the
/// "out of band" per-connection context the [`Authenticator`] contract
/// describes.
struct TokenAuthenticator {
    auth: Arc<AuthConfig>,
    principal: Arc<std::sync::Mutex<Option<Principal>>>,
    /// Multi-tenant only: the presented credentials, retained so the
    /// backend can re-resolve the principal against each requested
    /// namespace (`principal_for_in`) — a [`Principal`] does not carry its
    /// scope list. `None` for single-tenant connections (nothing retained).
    credentials_out: Option<Arc<std::sync::Mutex<Option<String>>>>,
}

#[async_trait]
impl Authenticator for TokenAuthenticator {
    async fn authenticate(
        &self,
        extra: &BTreeMap<String, Value>,
    ) -> std::result::Result<(), String> {
        let str_field = |key: &str| {
            extra.get(key).and_then(|v| match v {
                Value::String(s) => Some(s.as_str()),
                _ => None,
            })
        };
        let scheme = str_field("scheme").unwrap_or("none");
        if scheme != "basic" && scheme != "bearer" {
            return Err(format!("unsupported auth scheme `{scheme}`"));
        }
        match str_field("credentials").and_then(|c| self.auth.principal_for(c)) {
            Some(p) => {
                *self.principal.lock().expect("bolt principal lock poisoned") = Some(p);
                if let Some(slot) = &self.credentials_out {
                    *slot.lock().expect("bolt credentials lock poisoned") =
                        str_field("credentials").map(str::to_string);
                }
                Ok(())
            }
            None => Err("invalid credentials".into()),
        }
    }
}

/// Multi-tenant Bolt adapter (NDB-01 follow-up): routes each statement to
/// the namespace named by the Bolt `db` field — `session(database="acme")`
/// in the official drivers — falling back to the default namespace, and
/// enforcing the token's namespace scope per statement exactly like the
/// HTTP `require_auth_multi` middleware.
///
/// Execution delegates to a fresh single-namespace [`ServerBackend`] view
/// per auto-commit statement (Arc-cheap; always resolves the registry's
/// CURRENT namespace incarnation, so eviction/reopen behaves like HTTP). An
/// explicit transaction pins one delegate — and therefore one namespace and
/// its writer — from BEGIN to COMMIT/ROLLBACK; statements inside it carry
/// no `db` of their own.
pub struct MultiTenantBackend {
    shared: crate::shared::SharedAppState,
    principal: Arc<std::sync::Mutex<Option<Principal>>>,
    credentials: Arc<std::sync::Mutex<Option<String>>>,
    tx_delegate: Mutex<Option<Arc<ServerBackend>>>,
    /// Bookmark of the last auto-commit write, taken by
    /// `auto_commit_bookmark` (the per-statement delegate is gone by then).
    last_write_bookmark: std::sync::Mutex<Option<String>>,
}

impl MultiTenantBackend {
    pub fn new(
        shared: crate::shared::SharedAppState,
        principal: Arc<std::sync::Mutex<Option<Principal>>>,
        credentials: Arc<std::sync::Mutex<Option<String>>>,
    ) -> Self {
        Self {
            shared,
            principal,
            credentials,
            tx_delegate: Mutex::new(None),
            last_write_bookmark: std::sync::Mutex::new(None),
        }
    }

    /// Resolve `db` to a single-namespace delegate: enforce the token's
    /// namespace scope, open (or fetch) the namespace, and wrap its state.
    async fn delegate_for(&self, db: Option<&str>) -> Result<Arc<ServerBackend>, BackendError> {
        let namespace = db
            .unwrap_or(self.shared.default_namespace.as_str())
            .to_string();
        // Scope gate, HTTP parity: open mode grants anonymous read-write in
        // every namespace; an authenticated token must be scoped to (or
        // unscoped for) the requested namespace.
        let scoped: Option<Principal> = if self.shared.auth.is_open() {
            None
        } else {
            let creds = self
                .credentials
                .lock()
                .expect("bolt credentials lock poisoned")
                .clone();
            let Some(creds) = creds else {
                return Err(BackendError::Forbidden("not authenticated".into()));
            };
            match self.shared.auth.principal_for_in(&creds, &namespace) {
                Some(p) => Some(p),
                None => {
                    return Err(BackendError::Forbidden(format!(
                        "token not scoped to namespace `{namespace}`"
                    )))
                }
            }
        };
        let ns_state = self
            .shared
            .registry
            .get_or_open(&namespace)
            .await
            .map_err(|e| BackendError::Other(format!("namespace `{namespace}`: {e}")))?;
        let state = crate::AppState::for_namespace(&self.shared, &ns_state);
        Ok(Arc::new(ServerBackend::new(
            state,
            Arc::new(std::sync::Mutex::new(scoped)),
        )))
    }

    async fn open_tx_delegate(&self) -> Result<Arc<ServerBackend>, BackendError> {
        self.tx_delegate
            .lock()
            .await
            .clone()
            .ok_or_else(|| BackendError::Other("no open transaction".into()))
    }
}

#[async_trait]
impl Backend for MultiTenantBackend {
    async fn admit_request_decode(
        &self,
        wire_bytes: usize,
    ) -> std::result::Result<Option<Box<dyn DecodeAdmissionGuard>>, BackendError> {
        let projected = MessageMemoryBudget::estimated_bytes_for_wire(wire_bytes);
        let reservation = self
            .shared
            .memory
            .reserve_query_headroom(projected)
            .await
            .map_err(memory_pressure_error)?;
        Ok(Some(Box::new(reservation)))
    }

    async fn run(
        &self,
        cypher: &str,
        params: Params,
    ) -> std::result::Result<RunOutcome, BackendError> {
        self.delegate_for(None).await?.run(cypher, params).await
    }

    async fn run_with_cancellation(
        &self,
        cypher: &str,
        params: Params,
        cancellation: RunCancellation,
    ) -> std::result::Result<RunOutcome, BackendError> {
        self.run_with_cancellation_on(None, cypher, params, cancellation)
            .await
    }

    async fn run_with_cancellation_on(
        &self,
        db: Option<&str>,
        cypher: &str,
        params: Params,
        cancellation: RunCancellation,
    ) -> std::result::Result<RunOutcome, BackendError> {
        self.run_with_config(db, cypher, params, cancellation, &TxConfig::default())
            .await
    }

    // 3.6 c-bolt: the delegate resolves the RUN's `tx_timeout` against its
    // namespace's timeouts.
    async fn run_with_config(
        &self,
        db: Option<&str>,
        cypher: &str,
        params: Params,
        cancellation: RunCancellation,
        config: &TxConfig,
    ) -> std::result::Result<RunOutcome, BackendError> {
        let delegate = self.delegate_for(db).await?;
        let outcome = delegate
            .run_with_config(None, cypher, params, cancellation, config)
            .await?;
        let bookmark = if outcome.statement_type != StatementType::Read {
            delegate.auto_commit_bookmark(None).await
        } else {
            None
        };
        *self
            .last_write_bookmark
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = bookmark;
        Ok(outcome)
    }

    async fn auto_commit_bookmark(&self, _db: Option<&str>) -> Option<String> {
        self.last_write_bookmark
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }

    async fn await_version(
        &self,
        db: Option<&str>,
        bookmarks: &[namidb_bolt::Bookmark],
    ) -> std::result::Result<(), BackendError> {
        // 3.6 c-replica: a replica waits in the namespace's delegate.
        if self.shared.registry.replica_settings().is_some() {
            let delegate = self.delegate_for(db).await?;
            return delegate.await_version(None, bookmarks).await;
        }
        // A primary never waits; the namespace is not opened just to count.
        let namespace = db.unwrap_or(self.shared.default_namespace.as_str());
        // 3.6 c-write (SRV-8): bookmarks naming this namespace open it (the
        // statement that follows would) so a pending claim is waited for.
        if namidb_bolt::Bookmark::min_version_for(bookmarks, namespace).is_some() {
            if let Ok(delegate) = self.delegate_for(db).await {
                return delegate.await_version(db, bookmarks).await;
            }
        }
        crate::version_token::observe_bookmarks(namespace, bookmarks, None);
        Ok(())
    }

    // 3.6 cf-replica (REP-8): every namespace of a replica process follows
    // the same settings; no namespace is opened to refuse.
    async fn refuse_before_bookmark_wait(
        &self,
        _db: Option<&str>,
        read_only: bool,
        cypher: Option<&str>,
    ) -> Option<BackendError> {
        let settings = self.shared.registry.replica_settings()?;
        if !crate::replica::refuse_writes_early() {
            return None;
        }
        let writes = match cypher {
            Some(cypher) => crate::replica::refuses_statement_early(cypher),
            None => !read_only && !settings.write_begin_as_read,
        };
        writes.then(|| crate::replica::Refusal::NotPrimary.into_bolt())
    }

    // 3.6 cf-replica (REP-4)
    fn route_writers(&self) -> Option<Vec<String>> {
        crate::replica::route_writers(self.shared.registry.replica_settings()?)
    }

    async fn begin_tx(&self) -> std::result::Result<(), BackendError> {
        self.begin_tx_on(None).await
    }

    async fn begin_tx_on(&self, db: Option<&str>) -> std::result::Result<(), BackendError> {
        self.begin_tx_on_mode(db, false).await
    }

    async fn begin_tx_on_mode(
        &self,
        db: Option<&str>,
        read_only: bool,
    ) -> std::result::Result<(), BackendError> {
        self.begin_tx_with_config(db, read_only, &TxConfig::default())
            .await
            .map(|_| ())
    }

    // 3.6 c-bolt: the pinned delegate holds the transaction's budget.
    async fn begin_tx_with_config(
        &self,
        db: Option<&str>,
        read_only: bool,
        config: &TxConfig,
    ) -> std::result::Result<Option<std::time::Duration>, BackendError> {
        let delegate = self.delegate_for(db).await?;
        let budget = delegate
            .begin_tx_with_config(None, read_only, config)
            .await?;
        *self.tx_delegate.lock().await = Some(delegate);
        Ok(budget)
    }

    async fn run_in_tx(
        &self,
        cypher: &str,
        params: Params,
    ) -> std::result::Result<RunOutcome, BackendError> {
        self.open_tx_delegate()
            .await?
            .run_in_tx(cypher, params)
            .await
    }

    async fn run_in_tx_with_cancellation(
        &self,
        cypher: &str,
        params: Params,
        cancellation: RunCancellation,
    ) -> std::result::Result<RunOutcome, BackendError> {
        self.open_tx_delegate()
            .await?
            .run_in_tx_with_cancellation(cypher, params, cancellation)
            .await
    }

    async fn commit_tx(&self) -> std::result::Result<(), BackendError> {
        // The delegate stays in the slot through COMMIT so the bookmark
        // read that follows resolves against the committed namespace; the
        // next BEGIN replaces it.
        self.open_tx_delegate().await?.commit_tx().await
    }

    async fn rollback_tx(&self) -> std::result::Result<(), BackendError> {
        // ROLLBACK must be idempotent-ish for session unwinding: with no
        // open transaction it is a no-op, mirroring the default Backend.
        let delegate = self.tx_delegate.lock().await.take();
        match delegate {
            Some(d) => d.rollback_tx().await,
            None => Ok(()),
        }
    }

    async fn current_bookmark(&self) -> Option<String> {
        match self.tx_delegate.lock().await.clone() {
            Some(d) => d.current_bookmark().await,
            None => None,
        }
    }

    async fn logoff(&self) {
        *self.principal.lock().expect("bolt principal lock poisoned") = None;
        *self
            .credentials
            .lock()
            .expect("bolt credentials lock poisoned") = None;
        let delegate = self.tx_delegate.lock().await.take();
        if let Some(d) = delegate {
            let _ = d.rollback_tx().await;
        }
    }
}

/// Build the per-connection [`AuthPolicy`]: `Open` when no tokens are
/// configured, otherwise a [`TokenAuthenticator`] that records the resolved
/// principal for the backend's write gate.
fn make_policy(
    auth: &Arc<AuthConfig>,
    principal: Arc<std::sync::Mutex<Option<Principal>>>,
) -> AuthPolicy {
    make_policy_with_credentials(auth, principal, None)
}

/// [`make_policy`] variant that also captures the presented credentials for
/// the multi-tenant backend's per-namespace scope checks.
fn make_policy_with_credentials(
    auth: &Arc<AuthConfig>,
    principal: Arc<std::sync::Mutex<Option<Principal>>>,
    credentials_out: Option<Arc<std::sync::Mutex<Option<String>>>>,
) -> AuthPolicy {
    if auth.is_open() {
        AuthPolicy::Open
    } else {
        AuthPolicy::Custom(Arc::new(TokenAuthenticator {
            auth: auth.clone(),
            principal,
            credentials_out,
        }))
    }
}

/// Bind the Bolt listener and serve sessions until the process exits.
fn bolt_message_memory_budget_bytes(
    memory_max_bytes: usize,
    configured: Option<&str>,
) -> anyhow::Result<usize> {
    if let Some(raw) = configured {
        let parsed = raw.parse::<usize>().map_err(|error| {
            anyhow::anyhow!("NAMIDB_BOLT_MEMORY_BUDGET_BYTES must be a positive integer: {error}")
        })?;
        if parsed == 0 {
            anyhow::bail!("NAMIDB_BOLT_MEMORY_BUDGET_BYTES must be greater than zero");
        }
        return Ok(parsed);
    }
    if memory_max_bytes > 0 {
        // Leave the other half for memtables, caches, result rows, the
        // allocator, and storage maintenance. The message budget itself
        // charges decode/query amplification rather than raw wire bytes.
        return Ok((memory_max_bytes / 2).max(1));
    }
    Ok(DEFAULT_MESSAGE_MEMORY_BUDGET_BYTES)
}

fn bolt_partial_message_timeout(
    configured: Option<&str>,
) -> anyhow::Result<Option<std::time::Duration>> {
    let timeout = match configured {
        Some(raw) => humantime::parse_duration(raw).map_err(|error| {
            anyhow::anyhow!(
                "NAMIDB_BOLT_PARTIAL_MESSAGE_TIMEOUT must be a duration such as 120s: {error}"
            )
        })?,
        None => std::time::Duration::from_secs(120),
    };
    Ok((!timeout.is_zero()).then_some(timeout))
}

pub async fn serve(
    state: AppState,
    listen: std::net::SocketAddr,
    auth: Arc<AuthConfig>,
    tx_timeout: std::time::Duration,
    post_auth_message_bytes: usize,
    shutdown: tokio::sync::watch::Receiver<bool>,
    tls: Option<tokio_rustls::TlsAcceptor>,
) -> anyhow::Result<()> {
    serve_tenancy(
        BoltTenancy::Single(state),
        listen,
        auth,
        tx_timeout,
        post_auth_message_bytes,
        shutdown,
        tls,
    )
    .await
}

/// Multi-tenant Bolt listener: statements route to the namespace named by
/// the Bolt `db` field (driver `session(database=...)`), defaulting to the
/// shared state's default namespace. See [`MultiTenantBackend`].
#[allow(clippy::too_many_arguments)]
pub async fn serve_multi(
    shared: crate::shared::SharedAppState,
    listen: std::net::SocketAddr,
    auth: Arc<AuthConfig>,
    tx_timeout: std::time::Duration,
    post_auth_message_bytes: usize,
    shutdown: tokio::sync::watch::Receiver<bool>,
    tls: Option<tokio_rustls::TlsAcceptor>,
) -> anyhow::Result<()> {
    serve_tenancy(
        BoltTenancy::Multi(shared),
        listen,
        auth,
        tx_timeout,
        post_auth_message_bytes,
        shutdown,
        tls,
    )
    .await
}

/// What a Bolt listener serves: one namespace, or the whole registry routed
/// by the Bolt `db` field.
#[derive(Clone)]
enum BoltTenancy {
    Single(AppState),
    Multi(crate::shared::SharedAppState),
}

impl BoltTenancy {
    fn memory(&self) -> &Arc<crate::memory::MemoryGovernor> {
        match self {
            BoltTenancy::Single(state) => &state.memory,
            BoltTenancy::Multi(shared) => &shared.memory,
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn serve_tenancy(
    tenancy: BoltTenancy,
    listen: std::net::SocketAddr,
    auth: Arc<AuthConfig>,
    tx_timeout: std::time::Duration,
    post_auth_message_bytes: usize,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
    tls: Option<tokio_rustls::TlsAcceptor>,
) -> anyhow::Result<()> {
    if post_auth_message_bytes == 0 {
        anyhow::bail!("Bolt post-auth message limit must be greater than zero");
    }
    let message_memory_budget_bytes = bolt_message_memory_budget_bytes(
        tenancy.memory().max_bytes(),
        std::env::var("NAMIDB_BOLT_MEMORY_BUDGET_BYTES")
            .ok()
            .as_deref(),
    )?;
    let message_memory_budget =
        Arc::new(MessageMemoryBudget::try_new(message_memory_budget_bytes)?);
    let partial_message_timeout = bolt_partial_message_timeout(
        std::env::var("NAMIDB_BOLT_PARTIAL_MESSAGE_TIMEOUT")
            .ok()
            .as_deref(),
    )?;
    // `Duration::ZERO` disables the per-transaction idle timeout.
    let tx_idle_timeout = (!tx_timeout.is_zero()).then_some(tx_timeout);
    // 3.8 W7: the same deep accept backlog as the HTTP listener.
    let listener = crate::bind_listener(listen)?;
    info!(addr = %listen, "namidb bolt listening");
    // The HELLO `server` agent must look like a Neo4j build or the
    // official drivers (and GUIs built on them: gdotv, Neo4j Browser,
    // Bloom) reject the connection with "Server does not identify as a
    // genuine Neo4j instance". Memgraph and Amazon Neptune present a
    // `Neo4j/<version>` agent for exactly this reason; the Bolt endpoint
    // exists for driver compatibility, so we default to one too.
    // Override via `NAMIDB_BOLT_SERVER_AGENT` (e.g. to the honest
    // `NamiDB/<version>` when talking to a lenient client).
    let agent =
        std::env::var("NAMIDB_BOLT_SERVER_AGENT").unwrap_or_else(|_| "Neo4j/5.13.0".to_string());
    info!(server_agent = %agent, "bolt server agent");

    // Cap concurrent Bolt connections so a flood of idle/slowloris sockets
    // cannot exhaust file descriptors, tasks, and memory. Overridable via
    // `NAMIDB_BOLT_MAX_CONNECTIONS`; a rejected connection is closed immediately
    // rather than queued. The handshake timeout bounds how long a connection
    // may occupy a permit before completing the (unauthenticated) handshake.
    let max_conns = std::env::var("NAMIDB_BOLT_MAX_CONNECTIONS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1024);
    let conn_limit = Arc::new(tokio::sync::Semaphore::new(max_conns));
    let handshake_timeout = Some(std::time::Duration::from_secs(10));
    info!(max_connections = max_conns, "bolt connection cap");
    info!(
        post_auth_message_bytes,
        pre_auth_message_bytes = namidb_bolt::message::PRE_AUTH_MESSAGE_BYTES,
        "bolt message limits"
    );
    info!(
        message_memory_budget_bytes = message_memory_budget.capacity_bytes(),
        estimated_bytes_per_wire_byte = MESSAGE_MEMORY_BYTES_PER_WIRE_BYTE,
        partial_message_timeout_ms = partial_message_timeout
            .map(|timeout| timeout.as_millis() as u64)
            .unwrap_or(0),
        "bolt authenticated-message memory admission"
    );
    loop {
        let (socket, peer) = tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok(p) => p,
                Err(e) => {
                    error!(error = %e, "bolt accept failed");
                    continue;
                }
            },
            // Stop accepting new connections on shutdown (SIGTERM/SIGINT). The
            // HTTP server drains in parallel; in-flight Bolt sessions finish on
            // their own tasks.
            _ = shutdown.wait_for(|stop| *stop) => {
                info!("shutdown signalled, bolt listener stopping");
                break;
            }
        };
        // Acquire a connection permit before doing any per-connection work.
        // At the cap the socket is dropped (closed) instead of spawning an
        // unbounded task — hard backpressure against connection floods.
        let permit = match conn_limit.clone().try_acquire_owned() {
            Ok(p) => p,
            Err(_) => {
                warn!(%peer, max = max_conns, "bolt connection cap reached; rejecting");
                continue;
            }
        };
        if let Err(e) = socket.set_nodelay(true) {
            warn!(error = %e, %peer, "set_nodelay failed");
        }
        let tenancy = tenancy.clone();
        let message_memory_budget = Arc::clone(&message_memory_budget);
        // One principal cell per connection, shared between the authenticator
        // (which sets it at LOGON) and the backend (which reads it on every
        // write). `None` until authenticated; open mode leaves it `None`.
        // Multi-tenant additionally captures the presented credentials so
        // the backend can scope-check each requested namespace.
        let principal = Arc::new(std::sync::Mutex::new(None));
        let credentials = Arc::new(std::sync::Mutex::new(None));
        let policy = match &tenancy {
            BoltTenancy::Single(_) => make_policy(&auth, principal.clone()),
            BoltTenancy::Multi(_) => {
                make_policy_with_credentials(&auth, principal.clone(), Some(credentials.clone()))
            }
        };
        let info = ServerInfo {
            agent: agent.clone(),
            connection_id: Uuid::now_v7().to_string(),
        };
        let tls = tls.clone();
        tokio::spawn(async move {
            // Hold the permit for the whole connection lifetime; dropping the
            // task (any exit path) releases it back to the semaphore.
            let _permit = permit;
            let backend: Arc<dyn Backend> = match tenancy {
                BoltTenancy::Single(state) => Arc::new(ServerBackend::new(state, principal)),
                BoltTenancy::Multi(shared) => {
                    Arc::new(MultiTenantBackend::new(shared, principal, credentials))
                }
            };
            let run_config = SessionRunConfig {
                tx_idle_timeout,
                handshake_timeout,
                post_auth_message_bytes,
                message_memory_budget,
                partial_message_timeout,
                peer,
            };
            // `Session` is generic over the transport, so the only fork is the
            // optional TLS handshake on the accepted socket.
            match tls {
                Some(acceptor) => {
                    // Bound the TLS handshake too: a client that opens the
                    // socket but never drives the handshake must not pin the
                    // permit/task indefinitely.
                    let accepted = match handshake_timeout {
                        Some(t) => match tokio::time::timeout(t, acceptor.accept(socket)).await {
                            Ok(r) => r,
                            Err(_) => {
                                warn!(%peer, "bolt TLS handshake timed out");
                                return;
                            }
                        },
                        None => acceptor.accept(socket).await,
                    };
                    match accepted {
                        Ok(stream) => run_session(stream, info, policy, backend, run_config).await,
                        Err(e) => warn!(error = %e, %peer, "bolt TLS handshake failed"),
                    }
                }
                None => run_session(socket, info, policy, backend, run_config).await,
            }
        });
    }
    // Sessions accepted before the stop run on detached tasks; without a
    // barrier here the process could exit mid-transaction the moment HTTP
    // finished draining (fourth field report, item 61).
    drain_sessions(&conn_limit, max_conns).await;
    Ok(())
}

/// Upper bound on waiting for in-flight Bolt sessions after the listener
/// stops accepting. Long enough for a normal statement to finish under the
/// default timeouts; short enough that one wedged session cannot pin process
/// shutdown past a supervisor's grace period.
const SESSION_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(25);

/// Wait until every session task has released its connection permit, bounded
/// by [`SESSION_DRAIN_TIMEOUT`]. Reacquiring the full permit count is the
/// proof that all detached session tasks have exited, since each holds its
/// permit for the whole connection lifetime.
async fn drain_sessions(conn_limit: &Arc<tokio::sync::Semaphore>, max_conns: usize) {
    let all_permits = u32::try_from(max_conns).unwrap_or(u32::MAX);
    match tokio::time::timeout(SESSION_DRAIN_TIMEOUT, conn_limit.acquire_many(all_permits)).await {
        Ok(Ok(_reacquired)) => info!("bolt sessions drained"),
        // The connection semaphore is never closed; do not block shutdown on
        // a would-be logic error here.
        Ok(Err(_)) => {}
        Err(_) => {
            let abandoned = max_conns.saturating_sub(conn_limit.available_permits());
            warn!(
                abandoned_sessions = abandoned,
                timeout_secs = SESSION_DRAIN_TIMEOUT.as_secs(),
                "bolt session drain timed out; abandoning in-flight sessions"
            );
        }
    }
}

/// Build and run one Bolt session over any byte stream — a plain `TcpStream`
/// or a TLS stream. `Session` is generic over the transport, so TLS adds only
/// a handshake in front of the same session loop.
struct SessionRunConfig {
    tx_idle_timeout: Option<std::time::Duration>,
    handshake_timeout: Option<std::time::Duration>,
    post_auth_message_bytes: usize,
    message_memory_budget: Arc<MessageMemoryBudget>,
    partial_message_timeout: Option<std::time::Duration>,
    peer: std::net::SocketAddr,
}

async fn run_session<S>(
    socket: S,
    info: ServerInfo,
    policy: AuthPolicy,
    backend: Arc<dyn Backend>,
    config: SessionRunConfig,
) where
    S: tokio::io::AsyncReadExt + tokio::io::AsyncWriteExt + Unpin,
{
    // Cap total transaction lifetime so a client that stays under the idle
    // timeout cannot pin the shared writer forever. Overridable; default 5 min.
    let max_tx_lifetime = std::env::var("NAMIDB_BOLT_MAX_TX_LIFETIME")
        .ok()
        .and_then(|s| humantime::parse_duration(&s).ok())
        .or_else(|| Some(std::time::Duration::from_secs(300)));
    let session = Session::new(socket, info, policy, backend)
        .with_tx_idle_timeout(config.tx_idle_timeout)
        .with_handshake_timeout(config.handshake_timeout)
        .with_post_auth_message_bytes(config.post_auth_message_bytes)
        .with_message_memory_budget(config.message_memory_budget)
        .with_partial_message_timeout(config.partial_message_timeout)
        .with_max_tx_lifetime(max_tx_lifetime);
    if let Err(error) = session.run().await {
        match &error {
            BoltError::TooLarge { what, len, max } => warn!(
                peer = %config.peer,
                what,
                observed_bytes = len,
                max_bytes = max,
                "bolt session rejected oversized message"
            ),
            BoltError::MemoryBudgetExhausted {
                what,
                requested,
                available,
                capacity,
            } => warn!(
                peer = %config.peer,
                what,
                requested_bytes = requested,
                available_bytes = available,
                capacity_bytes = capacity,
                "bolt session rejected message under temporary memory pressure"
            ),
            _ => warn!(error = %error, peer = %config.peer, "bolt session ended with error"),
        }
    }
}

// `ParseError` is included for callers that want a custom Bolt error
// shape; today we collapse to a single `Syntax(String)` above.
#[allow(dead_code)]
fn parse_err_to_string(e: &ParseError) -> String {
    format!("{} at {}", e.message, e.span)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::Role;
    use namidb_core::{NodeId, Schema, Value as CoreValue};
    use namidb_storage::{NodeWriteRecord, SessionCaches};
    use object_store::ObjectStore;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use tokio::sync::Notify;

    #[test]
    fn bolt_message_budget_derives_from_memory_ceiling_and_accepts_override() {
        assert_eq!(
            bolt_message_memory_budget_bytes(0, None).unwrap(),
            DEFAULT_MESSAGE_MEMORY_BUDGET_BYTES
        );
        assert_eq!(
            bolt_message_memory_budget_bytes(2 * 1024 * 1024 * 1024, None).unwrap(),
            1024 * 1024 * 1024
        );
        assert_eq!(
            bolt_message_memory_budget_bytes(2 * 1024 * 1024 * 1024, Some("123456")).unwrap(),
            123_456
        );
        assert!(bolt_message_memory_budget_bytes(0, Some("0")).is_err());
        assert!(bolt_message_memory_budget_bytes(0, Some("not-a-number")).is_err());
        assert!(
            MessageMemoryBudget::try_new(namidb_bolt::MESSAGE_MEMORY_BASE_BYTES).is_err(),
            "boot must reject a budget that cannot decode one data byte"
        );
    }

    #[test]
    fn bolt_partial_message_timeout_has_safe_default_and_explicit_disable() {
        assert_eq!(
            bolt_partial_message_timeout(None).unwrap(),
            Some(std::time::Duration::from_secs(120))
        );
        assert_eq!(bolt_partial_message_timeout(Some("0s")).unwrap(), None);
        assert_eq!(
            bolt_partial_message_timeout(Some("750ms")).unwrap(),
            Some(std::time::Duration::from_millis(750))
        );
        assert!(bolt_partial_message_timeout(Some("later")).is_err());
    }

    /// The shutdown barrier that `serve_tenancy` runs after its accept loop
    /// breaks: it must not return while a session task still holds its
    /// connection permit. Paused time keeps the release deterministic.
    #[tokio::test(start_paused = true)]
    async fn shutdown_drain_waits_until_sessions_release_their_permits() {
        let max_conns = 4;
        let conn_limit = Arc::new(tokio::sync::Semaphore::new(max_conns));
        let held = conn_limit.clone().try_acquire_owned().unwrap();
        let released = Arc::new(AtomicBool::new(false));
        {
            let released = Arc::clone(&released);
            tokio::spawn(async move {
                // Well inside the drain bound: the barrier must wait for this
                // release rather than race past the held permit.
                tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                released.store(true, Ordering::SeqCst);
                drop(held);
            });
        }
        drain_sessions(&conn_limit, max_conns).await;
        assert!(
            released.load(Ordering::SeqCst),
            "drain returned while a session still held its permit"
        );
        assert_eq!(
            conn_limit.available_permits(),
            max_conns,
            "the barrier must give the reacquired permits back"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn shutdown_drain_is_bounded_when_a_session_never_exits() {
        let max_conns = 2;
        let conn_limit = Arc::new(tokio::sync::Semaphore::new(max_conns));
        let _held = conn_limit.clone().try_acquire_owned().unwrap();
        // Paused time: the 25s bound elapses deterministically instead of
        // stalling the test for real.
        drain_sessions(&conn_limit, max_conns).await;
        assert_eq!(
            conn_limit.available_permits(),
            max_conns - 1,
            "a timed-out drain must return the permits it did reacquire"
        );
    }

    /// Blocks exactly one cold SST read so a cancellation test can stop a
    /// write after it has acquired the global writer and staged an earlier
    /// clause, without relying on wall-clock timing.
    #[derive(Debug)]
    struct BlockOneSstGet {
        inner: Arc<dyn ObjectStore>,
        should_block: AtomicBool,
        started: Notify,
        release: Notify,
    }

    impl std::fmt::Display for BlockOneSstGet {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "BlockOneSstGet({})", self.inner)
        }
    }

    #[async_trait]
    impl ObjectStore for BlockOneSstGet {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if location.as_ref().contains("/sst/")
                && self.should_block.swap(false, Ordering::SeqCst)
            {
                self.started.notify_one();
                self.release.notified().await;
            }
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }
    }

    // A hook that denies everything — to prove the Bolt path consults it (the
    // gap the adversarial review found: Bolt used to skip the AuthzHook).
    struct DenyAll;
    #[async_trait]
    impl crate::authz::AuthzHook for DenyAll {
        async fn check(
            &self,
            _p: &Principal,
            _namespace: &str,
            _plan: &namidb_query::LogicalPlan,
        ) -> Result<(), crate::authz::Denied> {
            Err(crate::authz::Denied::new("denied by test policy"))
        }
    }

    async fn backend_with_authz(authz: Arc<dyn crate::authz::AuthzHook>) -> ServerBackend {
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-authz-test").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let state = AppState::new(writer, None, "test".into()).with_authz(authz);
        // Authenticated read-write principal, so the deny can't be attributed
        // to the role gate — it must come from the AuthzHook.
        let principal = Arc::new(std::sync::Mutex::new(Some(Principal {
            subject: "tester".into(),
            role: Role::ReadWrite,
            groups: vec![],
        })));
        ServerBackend::new(state, principal)
    }

    #[tokio::test]
    async fn bolt_run_query_consults_authz_hook_and_can_deny_reads() {
        let backend = backend_with_authz(Arc::new(DenyAll)).await;
        // A plain READ — the role gate would allow it; the hook must deny.
        let err = backend
            .run("MATCH (n) RETURN n", Params::new())
            .await
            .expect_err("deny-all hook must reject the read over Bolt");
        assert!(matches!(err, BackendError::Forbidden(_)), "got {err:?}");
    }

    #[tokio::test]
    async fn bolt_default_authz_allows_reads() {
        // NoOp default must not change behavior: the read succeeds.
        let backend = backend_with_authz(Arc::new(crate::authz::NoOpAuthz)).await;
        let out = backend.run("MATCH (n) RETURN n", Params::new()).await;
        assert!(out.is_ok(), "default authz should allow: {out:?}");
    }

    /// #203 review: a Bolt result is buffered in the session until the
    /// client pulls it, so the statement's working-memory budget, and its
    /// reservation in the shared query-memory pool, must live with the
    /// returned rows rather than end with execution. Otherwise many sessions
    /// holding unpulled results could together pass the process ceiling.
    #[tokio::test]
    async fn bolt_results_keep_their_query_memory_reservation_until_released() {
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-retained-budget").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        // A ceiling far above any test RSS: admission and the RSS probe stay
        // out of the way, the pool is what is observed.
        let governor = Arc::new(crate::memory::MemoryGovernor::new(64 << 30));
        let pool = Arc::clone(governor.query_memory_pool().unwrap());
        let state = AppState::new(writer, None, "bolt-retained".into())
            .with_memory_governor(Arc::clone(&governor));
        let backend = ServerBackend::new(state, Arc::new(std::sync::Mutex::new(None)));
        let read = "UNWIND range(1, 20000) AS i RETURN i, toString(i) AS s";

        // Auto-commit read.
        let outcome = backend.run(read, Params::new()).await.unwrap();
        assert_eq!(outcome.rows.len(), 20_000);
        assert!(outcome.retained.is_some());
        assert!(
            pool.reserved_bytes() >= 20_000 * 650,
            "buffered rows must stay reserved: {}",
            pool.reserved_bytes()
        );
        drop(outcome);
        assert_eq!(pool.reserved_bytes(), 0);

        // Auto-commit write returning rows.
        let outcome = backend
            .run("CREATE (n:N {i: 1}) RETURN n", Params::new())
            .await
            .unwrap();
        assert!(pool.reserved_bytes() > 0);
        drop(outcome);
        assert_eq!(pool.reserved_bytes(), 0);

        // In-transaction write and read.
        backend.begin_tx().await.unwrap();
        let write = backend
            .run_in_tx("CREATE (n:N {i: 2}) RETURN n", Params::new())
            .await
            .unwrap();
        let outcome = backend.run_in_tx(read, Params::new()).await.unwrap();
        assert!(pool.reserved_bytes() >= 20_000 * 650);
        drop(outcome);
        drop(write);
        assert_eq!(pool.reserved_bytes(), 0);
        backend.rollback_tx().await.unwrap();
    }

    /// A deadline that fired inside a storage read is the timeout ClientError
    /// on Bolt, which drivers do not retry, not the transient storage class.
    #[test]
    fn a_storage_deadline_is_a_bolt_timeout() {
        for error in [
            ExecError::Timeout,
            ExecError::Storage(namidb_storage::Error::Timeout),
        ] {
            assert_eq!(
                map_exec_err_ref(&error).code(),
                "Neo.ClientError.Transaction.TransactionTimedOut",
                "{error:?}"
            );
        }
    }

    /// Rows dropped before any commit were not applied: Bolt reports them
    /// as a TransientError so drivers retry, not as a client error.
    #[test]
    fn dropped_group_rows_map_to_a_transient_bolt_error() {
        let err = map_exec_err_ref(&ExecError::Runtime(crate::GROUP_ROWS_DROPPED.into()));
        assert_eq!(err.code(), "Neo.TransientError.General.DatabaseUnavailable");
        // 3.8 W6: tagged with its code and the retry advice.
        assert_eq!(
            err.message(),
            format!(
                "[write_rolled_back] {}; retry after 1000 ms",
                crate::GROUP_ROWS_DROPPED
            )
        );
    }

    /// A Bolt state under group commit with a 10 s write deadline and its
    /// committer running.
    async fn grouped_bolt_state(uri: &str, window: std::time::Duration) -> AppState {
        let (store, paths) = namidb_storage::parse_uri(uri).unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let state = AppState::new(writer, None, "bolt-grouped".into())
            .with_group_commit(window)
            .with_write_timeout(std::time::Duration::from_secs(10));
        state.spawn_group_committer();
        state
    }

    async fn bolt_count(backend: &ServerBackend, label: &str) -> i64 {
        let outcome = backend
            .run(
                &format!("MATCH (n:{label}) RETURN count(n) AS c"),
                Params::new(),
            )
            .await
            .unwrap();
        match outcome.rows[0].get("c") {
            Some(namidb_query::RuntimeValue::Integer(n)) => *n,
            other => panic!("count is not an integer: {other:?}"),
        }
    }

    /// Bolt auto-commit under group commit: a write that stages nothing must
    /// ACK at once instead of failing at the write deadline with "group
    /// commit still in flight past the write timeout".
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn bolt_grouped_noop_writes_ack_without_waiting_for_the_deadline() {
        let state = grouped_bolt_state(
            "memory://bolt-group-noop",
            std::time::Duration::from_millis(5),
        )
        .await;
        let backend = ServerBackend::new(state, Arc::new(std::sync::Mutex::new(None)));
        for query in [
            "MERGE (n:X {i: 1})",
            "MERGE (n:X {i: 1})",
            "UNWIND [] AS x CREATE (:X)",
            "MATCH (n:Nope) DELETE n",
        ] {
            tokio::time::timeout(
                std::time::Duration::from_secs(3),
                backend.run(query, Params::new()),
            )
            .await
            .unwrap_or_else(|_| panic!("{query}: no ACK within 3 s (write deadline 10 s)"))
            .unwrap_or_else(|e| panic!("{query}: {e:?}"));
        }
        assert_eq!(bolt_count(&backend, "X").await, 1);
    }

    /// A Bolt explicit transaction that takes the writer while grouped
    /// auto-commit rows are staged must commit and ACK them first. Before,
    /// its COMMIT sealed them without waking their waiters and its ROLLBACK
    /// discarded them, and either way the grouped write failed at the
    /// write deadline.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn bolt_begin_settles_grouped_writes_staged_ahead_of_it() {
        for commit in [false, true] {
            let uri = format!("memory://bolt-group-begin-{commit}");
            let state = grouped_bolt_state(&uri, std::time::Duration::from_millis(500)).await;
            let grouped = Arc::new(ServerBackend::new(
                state.clone(),
                Arc::new(std::sync::Mutex::new(None)),
            ));
            let tx = ServerBackend::new(state.clone(), Arc::new(std::sync::Mutex::new(None)));
            // The committer's window stays open until the ACK is checked.
            let window = crate::tests::hold_group_window(&state);

            let write = {
                let grouped = Arc::clone(&grouped);
                tokio::spawn(async move { grouped.run("CREATE (:G)", Params::new()).await })
            };
            let started = std::time::Instant::now();
            while state.writer.lock().await.pending_len() == 0 {
                assert!(started.elapsed() < std::time::Duration::from_secs(5));
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            // BEGIN lands inside the committer's 500 ms window.
            tx.begin_tx().await.unwrap();
            tx.run_in_tx("CREATE (:T)", Params::new()).await.unwrap();
            if commit {
                tx.commit_tx().await.unwrap();
            } else {
                tx.rollback_tx().await.unwrap();
            }
            tokio::time::timeout(std::time::Duration::from_secs(3), write)
                .await
                .unwrap_or_else(|_| panic!("commit={commit}: grouped write not ACKed in 3 s"))
                .unwrap()
                .unwrap_or_else(|e| panic!("commit={commit}: {e:?}"));
            drop(window);
            assert_eq!(bolt_count(&tx, "G").await, 1, "commit={commit}");
            assert_eq!(
                bolt_count(&tx, "T").await,
                i64::from(commit),
                "commit={commit}"
            );
        }
    }

    #[tokio::test]
    async fn bolt_memory_admission_precedes_introspection_and_begin_lock() {
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-memory-admission").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let governor = Arc::new(crate::memory::MemoryGovernor::new(1));
        let state = AppState::new(writer, None, "bolt-memory".into())
            .with_memory_governor(Arc::clone(&governor));
        let backend = ServerBackend::new(state.clone(), Arc::new(std::sync::Mutex::new(None)));

        // This query normally bypasses the parser/executor entirely. It must
        // still be rejected before it reads the schema snapshot.
        let introspection = backend
            .run("CALL db.labels()", Params::new())
            .await
            .expect_err("introspection must not bypass memory admission");
        assert!(
            matches!(&introspection, BackendError::Storage(text) if text.contains("memory pressure")),
            "got {introspection:?}"
        );

        // BEGIN is also a new unit of work and must fail before taking the
        // long-lived global writer lock.
        let begin = backend
            .begin_tx()
            .await
            .expect_err("BEGIN must be rejected under memory pressure");
        assert!(
            matches!(&begin, BackendError::Storage(text) if text.contains("memory pressure")),
            "got {begin:?}"
        );
        assert!(
            state.writer.try_lock().is_ok(),
            "a rejected BEGIN must not pin the writer"
        );
        assert_eq!(governor.rejected_queries(), 2);
    }

    /// An explicit transaction is held at the L0 hard bound like any data
    /// write: BEGIN waits for compaction and answers writer-busy when L0 does
    /// not drain in time, without pinning the writer.
    #[tokio::test]
    async fn bolt_begin_waits_at_the_l0_hard_bound_like_any_write() {
        const HARD_L0: usize = 3;
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-begin-l0-hard").unwrap();
        let mut writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        for i in 0..HARD_L0 {
            let mut properties = BTreeMap::new();
            properties.insert("n".to_string(), CoreValue::I64(i as i64));
            writer
                .upsert_node(
                    "P",
                    NodeId::new(),
                    &NodeWriteRecord {
                        properties,
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
            writer.commit_batch().await.unwrap();
            let schema = writer.snapshot().manifest().manifest.schema.clone();
            writer.flush(schema).await.unwrap();
        }
        let state = AppState::new(writer, None, "bolt-l0-hard".into())
            .with_write_hard_stall_l0(HARD_L0)
            .with_writer_lock_timeout(std::time::Duration::from_millis(300));
        let backend = ServerBackend::new(state.clone(), Arc::new(std::sync::Mutex::new(None)));
        let (_, refused_before) = crate::write_hard_stall_stats();
        let started = std::time::Instant::now();
        let begin = backend
            .begin_tx()
            .await
            .expect_err("BEGIN at the L0 hard bound must wait and be refused");
        assert!(
            matches!(&begin, BackendError::Storage(text) if text.contains("writer is busy")),
            "got {begin:?}"
        );
        assert!(started.elapsed() >= std::time::Duration::from_millis(300));
        assert!(crate::write_hard_stall_stats().1 > refused_before);
        assert!(
            state.writer.try_lock().is_ok(),
            "a refused BEGIN must not pin the writer"
        );
        {
            let mut w = state.writer.lock().await;
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.compact_l0(&schema).await.unwrap();
        }
        backend
            .begin_tx()
            .await
            .expect("BEGIN runs once L0 drained");
        backend
            .run_in_tx("CREATE (:T {k: 1})", Params::new())
            .await
            .unwrap();
        backend.commit_tx().await.unwrap();
    }

    /// Review finding rW45-3: a BEGIN waiting for the writer takes a
    /// `Parked` guard. It must not cancel the foreground count of another
    /// statement that is running, so maintenance keeps yielding to that
    /// statement while the BEGIN waits. (The counters are process-global:
    /// other tests can only add to the foreground side, never make this
    /// assertion fail.)
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_waiting_bolt_begin_does_not_cancel_a_running_statement() {
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-begin-parked").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let state = AppState::new(writer, None, "bolt-begin-parked".into())
            .with_writer_lock_timeout(std::time::Duration::from_secs(20));
        let backend = ServerBackend::new(state.clone(), Arc::new(std::sync::Mutex::new(None)));
        // Another connection holds the writer, so BEGIN parks on admission.
        let held = state.writer.lock().await;
        let parked_before = namidb_storage::background::parked_statements();
        let begin = tokio::spawn(async move {
            let result = backend.begin_tx().await;
            (backend, result)
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while namidb_storage::background::parked_statements() <= parked_before {
            assert!(
                std::time::Instant::now() < deadline,
                "BEGIN never parked on write admission"
            );
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        // A read statement runs now.
        let statement = namidb_storage::background::Foreground::new();
        assert!(
            namidb_storage::background::foreground_active(),
            "a parked BEGIN cancelled a running statement: maintenance would run \
             unthrottled beside it"
        );
        drop(statement);
        drop(held);
        let (backend, result) = begin.await.unwrap();
        result.expect("BEGIN runs once the writer is free");
        backend.rollback_tx().await.unwrap();
    }

    #[tokio::test]
    async fn bolt_commit_and_rollback_remain_available_under_memory_pressure() {
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-memory-close-tx").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let governor = Arc::new(crate::memory::MemoryGovernor::new(1));
        let state = AppState::new(writer, None, "bolt-memory-close".into())
            .with_memory_governor(Arc::clone(&governor));
        let backend = ServerBackend::new(state.clone(), Arc::new(std::sync::Mutex::new(None)));

        // Model a transaction that was admitted before pressure rose. Closing
        // it must not consult admission: COMMIT needs to release staged memory
        // and the writer lock, and ROLLBACK is the emergency escape hatch.
        let mut commit_writer = state.writer.clone().lock_owned().await;
        commit_writer
            .upsert_node(
                "T",
                NodeId::new(),
                &NodeWriteRecord {
                    properties: BTreeMap::from([("k".into(), CoreValue::I64(1))]),
                    schema_version: 0,
                    labels: vec![],
                },
            )
            .unwrap();
        *backend.tx.lock().await = Some(TxState::Write {
            writer: commit_writer,
            staged: true,
        });
        backend
            .commit_tx()
            .await
            .expect("COMMIT must remain available under pressure");

        let mut rollback_writer = state.writer.clone().lock_owned().await;
        rollback_writer
            .upsert_node(
                "T",
                NodeId::new(),
                &NodeWriteRecord {
                    properties: BTreeMap::from([("k".into(), CoreValue::I64(2))]),
                    schema_version: 0,
                    labels: vec![],
                },
            )
            .unwrap();
        *backend.tx.lock().await = Some(TxState::Write {
            writer: rollback_writer,
            staged: true,
        });
        backend
            .rollback_tx()
            .await
            .expect("ROLLBACK must remain available under pressure");
        assert!(
            state.writer.try_lock().is_ok(),
            "closing either transaction must release the writer"
        );
        assert_eq!(
            governor.rejected_queries(),
            0,
            "COMMIT/ROLLBACK must not run admission"
        );
    }

    /// With an admission wait configured, an auto-commit RUN waits in line
    /// for memory headroom (and RESET ends that wait at once), but a
    /// statement or request decode inside an explicit write transaction is
    /// checked once and refused at once: the transaction holds the single
    /// writer, and the memory it staged cannot drop before COMMIT.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn bolt_memory_waits_only_outside_write_transactions() {
        use std::time::{Duration, Instant};
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-memory-wait").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        // One byte: the process is always over this ceiling. Waits are
        // capped at 300 ms.
        let governor = Arc::new(
            crate::memory::MemoryGovernor::new(1).with_admission_wait(Duration::from_millis(300)),
        );
        let state = AppState::new(writer, None, "bolt-memory-wait".into())
            .with_memory_governor(Arc::clone(&governor));
        let backend = Arc::new(ServerBackend::new(
            state.clone(),
            Arc::new(std::sync::Mutex::new(None)),
        ));

        // Auto-commit: waits for the whole window, then one refusal.
        let started = Instant::now();
        let error = backend
            .run("RETURN 1 AS one", Params::new())
            .await
            .expect_err("over the ceiling for the whole window");
        assert!(
            matches!(&error, BackendError::Storage(text) if text.contains("memory pressure")),
            "got {error:?}"
        );
        assert!(started.elapsed() >= Duration::from_millis(300));
        assert_eq!(governor.rejected_queries(), 1);

        // RESET (cancellation) ends the wait without a refusal.
        let cancellation = RunCancellation::new();
        let run = tokio::spawn({
            let backend = Arc::clone(&backend);
            let cancellation = cancellation.clone();
            async move {
                backend
                    .run_with_cancellation("RETURN 1 AS one", Params::new(), cancellation)
                    .await
            }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let started = Instant::now();
        cancellation.cancel();
        let error = run.await.unwrap().expect_err("cancelled");
        assert!(
            matches!(&error, BackendError::Other(text) if text.contains("reset")),
            "got {error:?}"
        );
        assert!(started.elapsed() < Duration::from_millis(200));
        assert_eq!(
            governor.rejected_queries(),
            1,
            "a cancelled wait is not a refusal"
        );

        // Inside an open write transaction: refused at once, writer kept by
        // the transaction (not stalled behind a memory wait).
        let tx_writer = state.writer.clone().lock_owned().await;
        *backend.tx.lock().await = Some(TxState::Write {
            writer: tx_writer,
            staged: false,
        });
        let started = Instant::now();
        let error = backend
            .run_in_tx("RETURN 1 AS one", Params::new())
            .await
            .expect_err("over the ceiling");
        assert!(
            matches!(&error, BackendError::Storage(text) if text.contains("memory pressure")),
            "got {error:?}"
        );
        assert!(
            backend.admit_request_decode(64).await.is_err(),
            "decode inside a transaction is refused too"
        );
        assert!(
            started.elapsed() < Duration::from_millis(250),
            "no memory wait while the transaction holds the writer: {:?}",
            started.elapsed()
        );
        backend.rollback_tx().await.unwrap();
        assert!(state.writer.try_lock().is_ok());

        // Request decode outside a transaction waits in line for headroom.
        // A fixed 8 MiB resident set (other tests in this process move the
        // real one) under a ceiling half a message above it: a message's
        // projected decode memory does not fit, yet it would fit an empty
        // ceiling, so it is not refused as hopeless.
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-decode-wait").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let projected = MessageMemoryBudget::estimated_bytes_for_wire(64);
        let crowded = Arc::new(
            crate::memory::MemoryGovernor::new((8 << 20) + projected / 2)
                .with_admission_wait(Duration::from_millis(300))
                .with_resident_sampler(|| Some(8 << 20)),
        );
        let backend = ServerBackend::new(
            AppState::new(writer, None, "bolt-decode-wait".into())
                .with_memory_governor(Arc::clone(&crowded)),
            Arc::new(std::sync::Mutex::new(None)),
        );
        let started = Instant::now();
        assert!(backend.admit_request_decode(64).await.is_err());
        assert!(started.elapsed() >= Duration::from_millis(300));
    }

    /// Bolt auto-commit writes against a small memory limit: while the
    /// process sits at the reclaim threshold, below the ceiling, or so close
    /// to it that a fork's reservation in the ledger would cross it, every
    /// statement is admitted and runs queued on the writer instead of
    /// starting a concurrent-write fork whose lookups are not charged as they
    /// grow; with headroom back they fork again. 64 sessions writing at once
    /// all complete either way.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn bolt_writes_under_memory_pressure_queue_on_the_writer() {
        use std::sync::atomic::AtomicUsize;
        static RESIDENT: AtomicUsize = AtomicUsize::new(0);
        const MAX: usize = 1 << 30;
        let memory_fallbacks = || {
            crate::concurrent_write::metrics()
                .fallbacks
                .iter()
                .find(|(reason, _)| *reason == "memory")
                .map_or(0, |(_, count)| *count)
        };
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-write-pressure").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let governor = Arc::new(
            crate::memory::MemoryGovernor::new(MAX)
                .with_resident_sampler(|| Some(RESIDENT.load(Ordering::Relaxed))),
        );
        let state = AppState::new(writer, None, "bolt-write-pressure".into())
            .with_memory_governor(Arc::clone(&governor));
        let backend = |_| {
            Arc::new(ServerBackend::new(
                state.clone(),
                Arc::new(std::sync::Mutex::new(None)),
            ))
        };
        let write_all = |base: i64| {
            let sessions: Vec<_> = (0..64).map(backend).collect();
            async move {
                let runs = sessions.into_iter().enumerate().map(|(i, session)| {
                    tokio::spawn(async move {
                        let mut params = Params::new();
                        params.insert(
                            "id".into(),
                            namidb_query::RuntimeValue::Integer(base + i as i64),
                        );
                        session
                            .run("CREATE (:P {id: $id})", params)
                            .await
                            .map(|_| ())
                    })
                });
                for run in futures::future::join_all(runs).await {
                    run.unwrap().expect("admitted and written");
                }
            }
        };

        // 95% of the ceiling: past the reclaim threshold (90%), still
        // admitted at statement start.
        RESIDENT.store(MAX / 100 * 95, Ordering::Relaxed);
        let before = memory_fallbacks();
        write_all(0).await;
        assert!(
            memory_fallbacks() - before >= 64,
            "every write ran on the writer: {} of 64",
            memory_fallbacks() - before
        );
        assert_eq!(governor.rejected_queries(), 0);

        // Just below the threshold: the working set a fork reserves in the
        // ledger (at least 1 MiB) would cross it.
        RESIDENT.store(MAX / 10 * 9 - 64, Ordering::Relaxed);
        let before = memory_fallbacks();
        write_all(500).await;
        assert!(
            memory_fallbacks() - before >= 64,
            "the ledger's reservation kept every write on the writer: {} of 64",
            memory_fallbacks() - before
        );

        // Headroom back: the statements fork again.
        RESIDENT.store(MAX / 2, Ordering::Relaxed);
        let before = memory_fallbacks();
        let attempts = crate::concurrent_write::metrics().attempts;
        write_all(1_000).await;
        assert!(crate::concurrent_write::metrics().attempts > attempts);
        assert_eq!(memory_fallbacks(), before, "no write was held back");

        assert_eq!(bolt_count(&backend(0), "P").await, 192);
    }

    /// BEGIN with access mode `r` (every driver `execute_read`) runs on a
    /// snapshot: it neither waits for nor holds the writer lock, and it
    /// keeps reading the state it pinned at BEGIN.
    #[tokio::test]
    async fn read_mode_begin_does_not_take_writer_lock() {
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-read-tx").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let state = AppState::new(writer, None, "bolt-read-tx".into())
            .with_writer_lock_timeout(std::time::Duration::from_millis(50));
        let backend = ServerBackend::new(state.clone(), Arc::new(std::sync::Mutex::new(None)));
        backend
            .run("CREATE (:T {k: 1})", Params::new())
            .await
            .unwrap();

        let held = state.writer.clone().lock_owned().await;
        backend
            .begin_tx_on_mode(None, true)
            .await
            .expect("a read transaction must not wait for the writer");
        let count = || async {
            let out = backend
                .run_in_tx("MATCH (t:T) RETURN count(t) AS c", Params::new())
                .await
                .unwrap();
            out.rows[0].get("c").cloned()
        };
        assert_eq!(count().await, Some(namidb_query::RuntimeValue::Integer(1)));
        drop(held);

        // A commit after BEGIN stays invisible to the pinned snapshot.
        let other = ServerBackend::new(state.clone(), Arc::new(std::sync::Mutex::new(None)));
        other
            .run("CREATE (:T {k: 2})", Params::new())
            .await
            .unwrap();
        assert_eq!(count().await, Some(namidb_query::RuntimeValue::Integer(1)));
        backend.commit_tx().await.unwrap();
        assert!(state.writer.try_lock().is_ok());
    }

    /// The multi-tenant backend forwards the access mode to its namespace
    /// delegate, so a read BEGIN on a namespace whose writer is busy still
    /// opens instead of timing out on the writer lock.
    #[tokio::test]
    async fn multi_tenant_read_mode_begin_does_not_take_writer_lock() {
        use std::time::Duration;

        let (store, _) = namidb_storage::parse_uri("memory://mt-bolt-read-tx").unwrap();
        let metrics = crate::metrics::Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(crate::registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            Default::default(),
        ));
        let shared = crate::shared::SharedAppState::new(
            registry.clone(),
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Duration::from_millis(50),
            "acme".to_string(),
        );
        let backend = MultiTenantBackend::new(
            shared,
            Arc::new(std::sync::Mutex::new(None)),
            Arc::new(std::sync::Mutex::new(None)),
        );

        let ns = registry.get_or_open("acme").await.unwrap();
        let _held = ns.writer.clone().lock_owned().await;
        backend
            .begin_tx_on_mode(Some("acme"), true)
            .await
            .expect("a read transaction must not wait for the writer");
        backend
            .run_in_tx("MATCH (t:T) RETURN count(t) AS c", Params::new())
            .await
            .unwrap();
        backend.commit_tx().await.unwrap();
    }

    #[tokio::test]
    async fn read_mode_tx_rejects_write() {
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-read-tx-write").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let state = AppState::new(writer, None, "bolt-read-tx-write".into());
        let backend = ServerBackend::new(state.clone(), Arc::new(std::sync::Mutex::new(None)));

        backend.begin_tx_on_mode(None, true).await.unwrap();
        let err = backend
            .run_in_tx("CREATE (:T {k: 1})", Params::new())
            .await
            .expect_err("a read transaction must reject writes");
        assert_eq!(err.code(), "Neo.ClientError.Statement.AccessMode");
        backend.rollback_tx().await.unwrap();

        // Write mode is unchanged.
        backend.begin_tx_on_mode(None, false).await.unwrap();
        backend
            .run_in_tx("CREATE (:T {k: 1})", Params::new())
            .await
            .unwrap();
        backend.commit_tx().await.unwrap();
        let out = backend
            .run("MATCH (t:T) RETURN count(t) AS c", Params::new())
            .await
            .unwrap();
        assert_eq!(
            out.rows[0].get("c"),
            Some(&namidb_query::RuntimeValue::Integer(1))
        );
    }

    /// Regression for the fenced-writer dead end over Bolt: a COMMIT that
    /// hits the fence must trigger the automatic reopen so the next
    /// transaction on this server commits — no restart required.
    #[tokio::test]
    async fn bolt_commit_tx_recovers_after_writer_is_fenced() {
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-fence-recover").unwrap();
        let writer = namidb_storage::WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = AppState::new(writer, None, "bolt-fence".into());
        let principal = Arc::new(std::sync::Mutex::new(None));
        let backend = ServerBackend::new(state.clone(), principal);

        // An interloper claims the namespace, fencing the server's writer.
        let interloper = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        drop(interloper);

        // An explicit transaction stages a write; COMMIT hits the fence.
        backend.begin_tx().await.unwrap();
        backend
            .run_in_tx("CREATE (:T {k: 1})", Params::new())
            .await
            .unwrap();
        let err = backend
            .commit_tx()
            .await
            .expect_err("the commit must fail on the fence");
        assert!(matches!(err, BackendError::Storage(_)), "got {err:?}");

        // The failed COMMIT ran the reopen: the next transaction commits.
        backend.begin_tx().await.unwrap();
        backend
            .run_in_tx("CREATE (:T {k: 2})", Params::new())
            .await
            .unwrap();
        backend
            .commit_tx()
            .await
            .expect("the Bolt commit path must recover after the reopen");
        assert_eq!(state.writer_health.status(), "ok");

        // Only the recovered commit is visible; the fenced (never-ACKed)
        // transaction did not resurrect.
        let out = backend
            .run("MATCH (t:T) RETURN t.k AS k", Params::new())
            .await
            .unwrap();
        assert_eq!(out.rows.len(), 1, "exactly the recovered write is durable");
    }

    /// A client EOF during an unbounded write must cancel the reversible apply
    /// phase, discard clauses already staged by that statement, and release
    /// the single writer even when the configured lock timeout is disabled.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelled_run_discards_partial_batch_and_releases_writer() {
        let (_unused, paths) =
            namidb_storage::parse_uri("memory://bolt-cancel-releases-writer").unwrap();
        let blocking_store = Arc::new(BlockOneSstGet {
            inner: Arc::new(object_store::memory::InMemory::new()),
            should_block: AtomicBool::new(false),
            started: Notify::new(),
            release: Notify::new(),
        });
        let store: Arc<dyn ObjectStore> = blocking_store.clone();

        // Seed one cold SST without read caches, then reopen the writer so the
        // MATCH below has to reach the object store after staging `Partial`.
        let mut seeder = namidb_storage::WriterSession::open_with_caches(
            store.clone(),
            paths.clone(),
            SessionCaches::none(),
        )
        .await
        .unwrap();
        seeder
            .upsert_node(
                "Seed",
                NodeId::new(),
                &NodeWriteRecord {
                    properties: BTreeMap::from([("k".into(), CoreValue::I64(1))]),
                    schema_version: 0,
                    labels: vec![],
                },
            )
            .unwrap();
        seeder.commit_batch().await.unwrap();
        seeder.flush(Schema::empty()).await.unwrap();
        drop(seeder);

        let writer =
            namidb_storage::WriterSession::open_with_caches(store, paths, SessionCaches::none())
                .await
                .unwrap();
        let state = AppState::new(writer, None, "bolt-cancel".into());
        let backend = Arc::new(ServerBackend::new(
            state.clone(),
            Arc::new(std::sync::Mutex::new(None)),
        ));

        blocking_store.should_block.store(true, Ordering::SeqCst);
        let cancellation = RunCancellation::new();
        let task = {
            let backend = Arc::clone(&backend);
            let cancellation = cancellation.clone();
            tokio::spawn(async move {
                backend
                    .run_with_cancellation(
                        "CREATE (p:Partial {k: 9}) \
                         WITH p MATCH (s:Seed) RETURN s.k AS k",
                        Params::new(),
                        cancellation,
                    )
                    .await
            })
        };

        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            blocking_store.started.notified(),
        )
        .await
        .expect("write did not reach the blocked SST read");
        assert!(
            state.writer.try_lock().is_err(),
            "RUN must hold the writer while its apply phase is blocked"
        );

        cancellation.cancel();
        // 3.6 review (SRV-4): the blocked object-store read is never
        // released here. After the grace period the apply drops it (3.5.5
        // behaviour) and the writer comes back for the rollback.
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), task)
            .await
            .expect("cancelled RUN kept the writer pinned")
            .expect("cancelled RUN task panicked");
        assert!(
            matches!(result, Err(BackendError::Other(_))),
            "disconnect cancellation must terminate RUN, got {result:?}"
        );

        {
            let writer =
                tokio::time::timeout(std::time::Duration::from_secs(1), state.writer.lock())
                    .await
                    .expect("writer was not released after cancellation");
            assert_eq!(
                writer.pending_len(),
                0,
                "the clause staged before cancellation leaked into the next commit"
            );
        }

        backend
            .run("CREATE (:AfterCancel {k: 2})", Params::new())
            .await
            .expect("the next Bolt writer must make progress without restart");
        let partial = backend
            .run("MATCH (p:Partial) RETURN p", Params::new())
            .await
            .unwrap();
        assert!(
            partial.rows.is_empty(),
            "cancelled statement became visible later"
        );
        let after = backend
            .run("MATCH (n:AfterCancel) RETURN n.k AS k", Params::new())
            .await
            .unwrap();
        assert_eq!(after.rows.len(), 1, "subsequent committed write is visible");

        // No blocked future remains, but wake defensively if an object-store
        // implementation polls cancellation differently.
        blocking_store.release.notify_waiters();
    }

    #[tokio::test]
    async fn bolt_logoff_clears_principal() {
        let backend = backend_with_authz(Arc::new(crate::authz::NoOpAuthz)).await;
        // A principal is set; after LOGOFF it must be cleared (falls back to
        // anonymous, so a stale identity can't be reused).
        assert_eq!(backend.principal().subject, "tester");
        backend.logoff().await;
        assert_eq!(
            backend.principal().subject,
            Principal::anonymous_rw().subject,
            "logoff must clear the per-connection principal"
        );
    }

    /// 3.6 p2: an auto-commit write's bookmark names the namespace and a
    /// version at or above the one that made the write durable; COMMIT's
    /// bookmark uses the same form; sent bookmarks never block a primary.
    #[tokio::test]
    async fn auto_commit_write_bookmark_names_the_namespace_and_its_version() {
        let (store, paths) = namidb_storage::parse_uri("memory://bolt-bookmarks").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let state = AppState::new(writer, None, "bookmarks".into());
        let backend = ServerBackend::new(state.clone(), Arc::new(std::sync::Mutex::new(None)));
        let before = state.snapshot.manifest_version();
        let outcome = backend
            .run("CREATE (:A {v: 1})", Params::new())
            .await
            .unwrap();
        assert_ne!(outcome.statement_type, StatementType::Read);
        let after = state.snapshot.manifest_version();
        assert!(after > before, "the write committed a new version");
        let bookmark = backend.auto_commit_bookmark(None).await.unwrap();
        assert_eq!(bookmark, format!("namidb:bookmarks:v{after}"));
        let parsed = namidb_bolt::Bookmark::parse(&bookmark).unwrap();
        assert_eq!(parsed.version, after);
        // A bookmark from the future (another namespace incarnation) is
        // counted, not waited on.
        backend
            .await_version(
                None,
                &[namidb_bolt::Bookmark {
                    namespace: None,
                    version: after + 100,
                }],
            )
            .await
            .unwrap();
        backend.begin_tx().await.unwrap();
        backend
            .run_in_tx("CREATE (:A {v: 2})", Params::new())
            .await
            .unwrap();
        backend.commit_tx().await.unwrap();
        let committed = state.snapshot.manifest_version();
        assert!(committed > after);
        assert_eq!(
            backend.current_bookmark().await.unwrap(),
            format!("namidb:bookmarks:v{committed}")
        );
    }

    /// 3.6 review (SRV-5): a Bolt statement on a multi-tenant view keeps
    /// the view (and its writer handle) after the registry retired that
    /// incarnation. Its next writer acquisition (an auto-commit write, or
    /// the next batch of `CALL { … } IN TRANSACTIONS`) must be refused,
    /// never write, commit or recover through the evicted incarnation.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn view_of_retired_incarnation_refuses_writes() {
        let (store, _) = namidb_storage::parse_uri("memory://bolt-retired-view").unwrap();
        let metrics = crate::Metrics::new(env!("CARGO_PKG_VERSION"), std::time::Duration::ZERO);
        let registry = Arc::new(crate::registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            std::time::Duration::from_secs(3600),
            metrics.clone(),
            crate::registry::MaintenanceConfig::default(),
        ));
        let shared = crate::SharedAppState::new_with_memory(
            Arc::clone(&registry),
            Arc::new(crate::AuthConfig::open()),
            metrics,
            std::time::Duration::ZERO,
            std::time::Duration::ZERO,
            0,
            0,
            std::time::Duration::ZERO,
            0,
            0,
            Arc::new(crate::memory::MemoryGovernor::new(0)),
            std::time::Duration::ZERO,
            "default".to_string(),
        );
        let ns = registry.get_or_open("acme").await.expect("open acme");
        let view = crate::AppState::for_namespace(&shared, &ns);
        let backend = ServerBackend::new(view.clone(), Arc::new(std::sync::Mutex::new(None)));
        backend
            .run("CREATE (:Before {k: 1})", Params::new())
            .await
            .expect("a live incarnation writes");
        let before = ns.snapshot.load().manifest().manifest.version;

        ns.mark_retired();
        assert!(view
            .lock_writer_owned_for_write(WriterLockKind::Bolt)
            .await
            .is_none());
        assert!(view
            .lock_writer_for_write(WriterLockKind::Http)
            .await
            .is_none());
        let write = backend.run("CREATE (:After {k: 2})", Params::new()).await;
        assert!(write.is_err(), "retired view wrote: {write:?}");
        let batched = backend
            .run(
                "UNWIND range(1, 10) AS i CALL { WITH i CREATE (:A {i: i}) } \
                 IN TRANSACTIONS OF 2 ROWS",
                Params::new(),
            )
            .await;
        assert!(batched.is_err(), "retired view ran a batch: {batched:?}");
        assert_eq!(
            ns.snapshot.load().manifest().manifest.version,
            before,
            "nothing may commit through a retired incarnation"
        );
        assert_eq!(
            ns.writer.lock().await.pending_len(),
            0,
            "nothing may be staged on a retired incarnation"
        );
    }

    /// Every object-store request, by kind, while `counting` is on, and how
    /// many sequential rounds they formed: a round starts when a request
    /// begins with none in flight. Each counted request waits a few
    /// milliseconds so requests sent together (a `join!`) overlap.
    #[derive(Debug)]
    struct RoundCountingStore {
        inner: Arc<dyn ObjectStore>,
        counting: AtomicBool,
        log: std::sync::Mutex<Vec<(&'static str, String)>>,
        in_flight: std::sync::atomic::AtomicUsize,
        rounds: std::sync::atomic::AtomicUsize,
    }

    impl RoundCountingStore {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: Arc::new(object_store::memory::InMemory::new()),
                counting: AtomicBool::new(false),
                log: std::sync::Mutex::new(Vec::new()),
                in_flight: std::sync::atomic::AtomicUsize::new(0),
                rounds: std::sync::atomic::AtomicUsize::new(0),
            })
        }

        fn start(&self) {
            self.log.lock().unwrap().clear();
            self.rounds.store(0, Ordering::SeqCst);
            self.counting.store(true, Ordering::SeqCst);
        }

        /// `(requests by kind, rounds, the log)`, and stop counting.
        fn stop(
            &self,
        ) -> (
            BTreeMap<&'static str, usize>,
            usize,
            Vec<(&'static str, String)>,
        ) {
            self.counting.store(false, Ordering::SeqCst);
            let log = self.log.lock().unwrap().clone();
            let mut kinds = BTreeMap::new();
            for (kind, _) in &log {
                *kinds.entry(*kind).or_insert(0) += 1;
            }
            (kinds, self.rounds.load(Ordering::SeqCst), log)
        }

        fn note(&self, kind: &'static str, location: Option<&object_store::path::Path>) -> bool {
            if !self.counting.load(Ordering::SeqCst) {
                return false;
            }
            let key = location.map(|l| l.as_ref().to_string()).unwrap_or_default();
            self.log.lock().unwrap().push((kind, key));
            true
        }

        async fn timed<T>(
            &self,
            counted: bool,
            request: impl std::future::Future<Output = T>,
        ) -> T {
            if !counted {
                return request.await;
            }
            if self.in_flight.fetch_add(1, Ordering::SeqCst) == 0 {
                self.rounds.fetch_add(1, Ordering::SeqCst);
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            let out = request.await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            out
        }
    }

    impl std::fmt::Display for RoundCountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "RoundCountingStore({})", self.inner)
        }
    }

    #[async_trait]
    impl ObjectStore for RoundCountingStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            let counted = self.note("PUT", Some(location));
            self.timed(counted, self.inner.put_opts(location, payload, opts))
                .await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            let counted = self.note("PUT_MULTIPART", Some(location));
            self.timed(counted, self.inner.put_multipart_opts(location, opts))
                .await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            let kind = if options.head { "HEAD" } else { "GET" };
            let counted = self.note(kind, Some(location));
            self.timed(counted, self.inner.get_opts(location, options))
                .await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.note("LIST", prefix);
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            let counted = self.note("LIST", prefix);
            self.timed(counted, self.inner.list_with_delimiter(prefix))
                .await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            let counted = self.note("COPY", Some(to));
            self.timed(counted, self.inner.copy_opts(from, to, options))
                .await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.note("DELETE", None);
            self.inner.delete_stream(locations)
        }
    }

    /// 3.6.1: the object-store cost of ONE Bolt auto-commit write on a warm
    /// writer, as a monitoring probe sends it (`MERGE … SET … RETURN` under
    /// group commit, its bookmark taken for the closing SUCCESS and then
    /// presented by the next read). The budget is the commit protocol and
    /// nothing else: WAL PUT ∥ manifest body PUT, then pointer create (∥ the
    /// previous commit's deferred advisory `current.json`, when one is owed)
    /// — two sequential rounds, no read, no LIST. Fails if a request or a
    /// round is added to this path.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn bolt_auto_commit_write_costs_two_rounds_on_a_warm_writer() {
        let counting = RoundCountingStore::new();
        let store: Arc<dyn ObjectStore> = counting.clone();
        let (_, paths) = namidb_storage::parse_uri("memory://bolt-write-rounds").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let state = AppState::new(writer, None, "rounds".into())
            .with_group_commit(std::time::Duration::from_millis(5))
            .with_write_timeout(std::time::Duration::from_secs(10));
        state.spawn_group_committer();
        let backend = ServerBackend::new(state.clone(), Arc::new(std::sync::Mutex::new(None)));
        let write = |probe: &str, n: usize| {
            format!(
                "MERGE (c:Probe {{probe: '{probe}'}}) SET c.nonce = 'n{n}', c.at = {n} \
                 RETURN c.nonce AS nonce"
            )
        };
        let read =
            |probe: &str| format!("MATCH (c:Probe {{probe: '{probe}'}}) RETURN c.nonce AS nonce");
        // The probe property is indexed up front: an unindexed MERGE filter
        // would queue an automatic index build, whose background compaction
        // is not this write's cost.
        backend
            .run(
                "CREATE INDEX probe_key IF NOT EXISTS FOR (c:Probe) ON (c.probe)",
                Params::new(),
            )
            .await
            .unwrap();
        state.compaction_scheduler.wait_idle().await;
        // Warm: both probe nodes exist, are flushed to an SST (as a periodic
        // flush leaves them), and have been written and read since.
        for n in 0..3 {
            for probe in ["h", "b"] {
                backend.run(&write(probe, n), Params::new()).await.unwrap();
            }
        }
        {
            let mut w = state.writer.lock().await;
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.flush(schema).await.unwrap();
            state.snapshot.store(w.owned_snapshot());
        }
        state.compaction_scheduler.wait_idle().await;
        for n in 3..6 {
            for probe in ["h", "b"] {
                backend.run(&write(probe, n), Params::new()).await.unwrap();
                backend.run(&read(probe), Params::new()).await.unwrap();
            }
        }

        let mut n = 6;
        // (a) after another commit: this write carries that commit's
        // deferred advisory; (b) after the advisory was published (a flush
        // tick does that): only the three commit PUTs.
        for (case, owed) in [("after a commit", true), ("advisory published", false)] {
            backend.run(&write("h", n), Params::new()).await.unwrap();
            n += 1;
            if !owed {
                let w = state.writer.lock().await;
                w.manifest_store().publish_pending_advisory().await.unwrap();
            }
            state.compaction_scheduler.wait_idle().await;
            let before = state.snapshot.manifest_version();
            counting.start();
            let outcome = backend.run(&write("b", n), Params::new()).await.unwrap();
            let bookmark = backend.auto_commit_bookmark(None).await.unwrap();
            let parsed = namidb_bolt::Bookmark::parse(&bookmark).unwrap();
            backend
                .await_version(None, std::slice::from_ref(&parsed))
                .await
                .unwrap();
            let (kinds, rounds, log) = counting.stop();
            n += 1;
            assert_ne!(outcome.statement_type, StatementType::Read);
            assert!(
                matches!(outcome.rows[0].get("nonce"), Some(namidb_query::RuntimeValue::String(s)) if *s == format!("n{}", n - 1)),
                "{case}: the write answered {:?}",
                outcome.rows
            );
            // The bookmark denotes the durable commit, and a read made with
            // it sees the write.
            assert!(
                parsed.version > before,
                "{case}: bookmark {bookmark} not past v{before}"
            );
            assert!(state.snapshot.manifest_version() >= parsed.version);
            let seen = backend.run(&read("b"), Params::new()).await.unwrap();
            assert!(
                matches!(seen.rows[0].get("nonce"), Some(namidb_query::RuntimeValue::String(s)) if *s == format!("n{}", n - 1)),
                "{case}: read after the bookmark saw {:?}",
                seen.rows
            );
            let puts = kinds.get("PUT").copied().unwrap_or(0);
            let others: usize = kinds
                .iter()
                .filter(|(kind, _)| **kind != "PUT")
                .map(|(_, count)| count)
                .sum();
            let budget = if owed { 4 } else { 3 };
            assert_eq!(
                others, 0,
                "{case}: no read, LIST or delete on the write path: {log:?}"
            );
            assert!(puts <= budget, "{case}: {puts} PUTs > {budget}: {log:?}");
            assert!(
                rounds <= 2,
                "{case}: {rounds} sequential rounds > 2: {log:?}"
            );
            for (_, key) in &log {
                assert!(
                    key.contains("/wal/") || key.contains("/manifest/"),
                    "{case}: unexpected object {key}: {log:?}"
                );
            }
        }
    }
}

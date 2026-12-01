//! `DROP CONSTRAINT` serving (3.6 fddl, field item F1): the HTTP shape and
//! the shared apply step the Bolt path also uses. Mirrors `CREATE
//! CONSTRAINT`: write role + authz hook, the writer lock, one metadata-only
//! manifest commit on the statement's own task (`shielded_schema_ddl`), then
//! the snapshot is republished. Readers keep serving from the snapshot they
//! pinned; no data is rewritten.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;
use tokio::sync::Mutex;

use namidb_query::parser::ast::DropConstraintClause;
use namidb_storage::{DropConstraintTarget, SnapshotCell, WriterSession};

use crate::auth::Principal;
use crate::metrics::QueryKind;
use crate::recovery::WriterHealth;
use crate::registry::NamespaceState;
use crate::{
    authz, ddl_writer_section, namespace_retired_observation, shielded_schema_ddl,
    write_intake_rejection, CypherResponse, DdlSection, ErrorBody, ObservedQuery,
};

static DROPPED: AtomicU64 = AtomicU64::new(0);
static NOOP: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

/// `DROP CONSTRAINT` outcomes since start: dropped, no-op (`IF EXISTS` on a
/// missing constraint), failed.
pub(crate) fn drop_constraint_stats() -> (u64, u64, u64) {
    (
        DROPPED.load(Ordering::Relaxed),
        NOOP.load(Ordering::Relaxed),
        FAILED.load(Ordering::Relaxed),
    )
}

/// The clause's target in owned form: `(name, label, properties)`.
pub(crate) fn drop_target(
    c: &DropConstraintClause,
) -> (Option<String>, Option<String>, Vec<String>) {
    (
        c.name.as_ref().map(|n| n.name.clone()),
        c.label.as_ref().map(|l| l.name.clone()),
        c.properties.iter().map(|p| p.name.clone()).collect(),
    )
}

/// Drop the constraint under the held writer lock and republish the
/// snapshot. Shared by the HTTP and Bolt paths.
pub(crate) async fn apply_drop_constraint(
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    name: Option<&str>,
    label: Option<&str>,
    properties: &[String],
    if_exists: bool,
) -> Result<u64, namidb_storage::Error> {
    let before = writer.manifest_version();
    let result = writer
        .drop_unique_constraint(
            DropConstraintTarget {
                name,
                label,
                properties,
            },
            if_exists,
        )
        .await;
    match &result {
        Ok(version) if *version == before => {
            NOOP.fetch_add(1, Ordering::Relaxed);
        }
        Ok(_) => {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            snapshot.store(writer.owned_snapshot());
        }
        Err(_) => {
            FAILED.fetch_add(1, Ordering::Relaxed);
        }
    }
    result
}

/// HTTP shape for `DROP CONSTRAINT`: gate on role + authz, run the schema DDL
/// on its own task, return an empty `CypherResponse` on success.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_drop_constraint(
    writer: &Arc<Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    namespace_state: Option<&Arc<NamespaceState>>,
    authz: &Arc<dyn authz::AuthzHook>,
    clause: &DropConstraintClause,
    principal: &Principal,
    started: std::time::Instant,
) -> ObservedQuery {
    let forbidden = |status: StatusCode, error: String, kind: Option<QueryKind>| ObservedQuery {
        kind,
        ok: false,
        elapsed: started.elapsed(),
        response: (status, Json(ErrorBody { error })).into_response(),
    };
    if !principal.allows_write() {
        return forbidden(
            StatusCode::FORBIDDEN,
            "this token is read-only; schema commands are forbidden".into(),
            Some(QueryKind::Write),
        );
    }
    let (name, label, properties) = drop_target(clause);
    let op = authz::SchemaOp::DropConstraint {
        name: name.as_deref(),
        label: label.as_deref(),
        properties: &properties,
    };
    if let Err(denied) = authz.check_schema(principal, namespace, op).await {
        return forbidden(StatusCode::FORBIDDEN, denied.to_string(), None);
    }
    if let Some(rejection) = write_intake_rejection(writer_health) {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: rejection,
        };
    }
    let if_exists = clause.if_exists;
    let body = {
        let (writer, snapshot, writer_health) = (
            Arc::clone(writer),
            Arc::clone(snapshot),
            Arc::clone(writer_health),
        );
        let namespace = namespace.to_string();
        let namespace_state = namespace_state.cloned();
        async move {
            ddl_writer_section(
                &writer,
                &snapshot,
                &writer_health,
                &namespace,
                namespace_state.as_ref(),
                Box::new(move |w, s| {
                    Box::pin(async move {
                        apply_drop_constraint(
                            w,
                            s,
                            name.as_deref(),
                            label.as_deref(),
                            &properties,
                            if_exists,
                        )
                        .await
                    })
                }),
            )
            .await
        }
    };
    let result = match shielded_schema_ddl(namespace, "DROP CONSTRAINT", body).await {
        DdlSection::Retired => return namespace_retired_observation(started),
        DdlSection::Done(result) => result,
    };
    let elapsed = started.elapsed();
    match result {
        Ok(_) => ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: true,
            elapsed,
            response: Json(CypherResponse {
                columns: vec![],
                rows: vec![],
                write_outcome: None,
            })
            .into_response(),
        },
        Err(e) => {
            let status = match &e {
                namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_) => {
                    StatusCode::BAD_REQUEST
                }
                _ => StatusCode::SERVICE_UNAVAILABLE,
            };
            ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed,
                response: (
                    status,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
                    .into_response(),
            }
        }
    }
}

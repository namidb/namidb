//! 3.6 fcy: `CALL { … } IN TRANSACTIONS [OF n ROWS]`.
//!
//! The statement `<driving clauses> CALL { <body> } IN TRANSACTIONS OF n ROWS`
//! runs in two phases:
//!
//! 1. the driving clauses run ONCE as a read on the published snapshot,
//!    returning the variables the body imports;
//! 2. those rows are cut into batches of `n`, and each batch runs the body
//!    as its OWN write statement through the ordinary write section: its
//!    own writer acquisition, its own statement deadline, its own commit.
//!    The writer is released between batches, so other writers and the
//!    flush/compaction maintenance interleave, and a long write is never
//!    one unit against the statement limit.
//!
//! Node imports are re-read by id at the start of each batch, under the
//! writer, so the body never rewrites a node from a stale copy (an earlier
//! batch or another writer may have changed it since phase 1); a row whose
//! node was deleted meanwhile is skipped. Values that cannot be re-read
//! (relationships, paths, lists or maps holding entities) are accepted only
//! when the body updates no properties (`DELETE r`, `CREATE (a)-[:R]->(b)`),
//! where identity is all it uses.
//!
//! A failing batch stops the statement: the batches before it stay
//! committed and the error reports how many there were. Escape hatch:
//! `NAMIDB_IN_TRANSACTIONS=0` runs the statement as ONE transaction, the
//! plain `CALL { … }` semantics.

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use namidb_query::parser::ast::{self, Clause, Expression, ExpressionKind, Literal, Query};
use namidb_query::plan::lower::{
    in_transactions_imports_in, lower_in_transactions_batch, InTransactionsImport,
    IN_TRANSACTIONS_ROWS_PARAM,
};
use namidb_query::{LogicalPlan, Params, Row, RuntimeValue, StatsCatalog, WriteOutcome};

/// Neo4j's default batch size.
pub(crate) const DEFAULT_BATCH_ROWS: usize = 1000;

static STATEMENTS: AtomicU64 = AtomicU64::new(0);
static BATCHES: AtomicU64 = AtomicU64::new(0);
static ROWS: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

/// `(statements, committed batches, committed rows, failed statements)`
/// run as `CALL { … } IN TRANSACTIONS` (metrics).
pub fn counters() -> (u64, u64, u64, u64) {
    (
        STATEMENTS.load(Ordering::Relaxed),
        BATCHES.load(Ordering::Relaxed),
        ROWS.load(Ordering::Relaxed),
        FAILED.load(Ordering::Relaxed),
    )
}

/// `NAMIDB_IN_TRANSACTIONS` (default on). `0` runs an IN TRANSACTIONS
/// statement as one ordinary transaction.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off("NAMIDB_IN_TRANSACTIONS"))
}

/// `NAMIDB_IN_TRANSACTIONS_MAX_ROWS` (default 1,000,000): the most outer
/// rows the driving query may produce. More is refused, never truncated.
fn max_outer_rows() -> usize {
    static VALUE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("NAMIDB_IN_TRANSACTIONS_MAX_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(1_000_000)
    })
}

/// A prepared IN TRANSACTIONS statement.
pub(crate) struct Prepared {
    /// The driving query (`<prefix> RETURN <imports>`); `None` when the CALL
    /// is the first clause, which drives it with one empty row.
    outer: Option<Query>,
    call: ast::CallSubqueryClause,
    imports: Vec<String>,
    batch_rows: usize,
    /// The body updates properties (SET / REMOVE / MERGE actions).
    body_updates: bool,
    /// User parameters the body names; only these ride along each batch.
    body_params: Vec<String>,
}

/// `None` when `parsed` is not an IN TRANSACTIONS statement (or the feature
/// is off: the statement then runs as one transaction); `Some(Err(msg))`
/// for a malformed one (a client error).
pub(crate) fn prepare(parsed: &Query, params: &Params) -> Option<Result<Prepared, String>> {
    // EXPLAIN plans the statement as one transaction (the plain CALL plan).
    if parsed.explain || !parsed.has_call_in_transactions() || !enabled() {
        return None;
    }
    let Some((prefix, call)) = parsed.as_call_in_transactions() else {
        return Some(Err(
            "CALL { … } IN TRANSACTIONS must be the last clause of a single statement \
             (no RETURN after it, no UNION, not nested in another subquery)"
                .into(),
        ));
    };
    Some(prepare_call(parsed, prefix, call, params))
}

fn prepare_call(
    parsed: &Query,
    prefix: &[Clause],
    call: &ast::CallSubqueryClause,
    params: &Params,
) -> Result<Prepared, String> {
    let batch_rows = match call
        .in_transactions
        .as_ref()
        .and_then(|t| t.batch_rows.as_ref())
    {
        None => DEFAULT_BATCH_ROWS,
        Some(expr) => batch_size(expr, params)?,
    };
    let imports = in_transactions_imports_in(prefix, call).map_err(|e| e.message.clone())?;
    let outer = (!prefix.is_empty()).then(|| {
        let span = parsed.head.span;
        let items = if imports.is_empty() {
            vec![ast::ProjectionItem {
                expression: Expression {
                    kind: ExpressionKind::Literal(Literal::Integer(1)),
                    span,
                },
                alias: Some(ast::Identifier::new(" itx_one", span)),
                span,
            }]
        } else {
            imports
                .iter()
                .map(|name| ast::ProjectionItem {
                    expression: Expression {
                        kind: ExpressionKind::Variable(ast::Identifier::new(name.clone(), span)),
                        span,
                    },
                    alias: Some(ast::Identifier::new(name.clone(), span)),
                    span,
                })
                .collect()
        };
        let mut clauses = prefix.to_vec();
        clauses.push(Clause::Return(ast::ReturnClause {
            distinct: false,
            items,
            order_by: Vec::new(),
            skip: None,
            limit: None,
            span,
        }));
        Query {
            head: ast::SingleQuery {
                clauses,
                span: parsed.head.span,
            },
            tail: Vec::new(),
            explain: false,
            explain_verbose: false,
            explain_raw: false,
            span: parsed.span,
        }
    });
    let body_text = call.query.to_string();
    let body_params = params
        .keys()
        .filter(|name| body_text.contains(&format!("${name}")))
        .cloned()
        .collect();
    Ok(Prepared {
        outer,
        call: call.clone(),
        imports,
        batch_rows,
        body_updates: clauses_update_properties(&call.query.head.clauses),
        body_params,
    })
}

fn batch_size(expr: &Expression, params: &Params) -> Result<usize, String> {
    let value = match &expr.kind {
        ExpressionKind::Literal(Literal::Integer(n)) => Some(*n),
        ExpressionKind::Parameter(name) => match params.get(name) {
            Some(RuntimeValue::Integer(n)) => Some(*n),
            _ => None,
        },
        _ => None,
    };
    match value {
        Some(n) if n > 0 => Ok(n as usize),
        _ => Err(
            "IN TRANSACTIONS OF <n> ROWS needs a positive integer (a literal or a \
                  parameter)"
                .into(),
        ),
    }
}

/// Whether `clauses` (at any nesting) update properties in place.
fn clauses_update_properties(clauses: &[Clause]) -> bool {
    clauses.iter().any(|c| match c {
        Clause::Set(_) | Clause::Remove(_) => true,
        Clause::Merge(m) => !m.actions.is_empty(),
        Clause::Foreach(f) => clauses_update_properties(&f.body),
        Clause::CallSubquery(cs) => {
            clauses_update_properties(&cs.query.head.clauses)
                || cs
                    .query
                    .tail
                    .iter()
                    .any(|p| clauses_update_properties(&p.query.clauses))
        }
        _ => false,
    })
}

fn holds_entity(value: &RuntimeValue) -> bool {
    match value {
        RuntimeValue::Node(_) | RuntimeValue::Rel(_) | RuntimeValue::Path(_) => true,
        RuntimeValue::List(items) => items.iter().any(holds_entity),
        RuntimeValue::Map(entries) => entries.values().any(holds_entity),
        _ => false,
    }
}

/// Classify each import over the outer rows (see the module docs).
fn classify_imports(
    prepared: &Prepared,
    rows: &[Row],
) -> Result<Vec<InTransactionsImport>, String> {
    let mut out = Vec::with_capacity(prepared.imports.len());
    for name in &prepared.imports {
        let (mut node, mut nullable, mut other) = (false, false, false);
        for row in rows {
            match row.get(name) {
                Some(RuntimeValue::Node(_)) => node = true,
                None | Some(RuntimeValue::Null) => nullable = true,
                Some(v) if holds_entity(v) => {
                    if prepared.body_updates {
                        return Err(format!(
                            "CALL {{ … }} IN TRANSACTIONS cannot import `{name}` (a relationship, \
                             path or collection of entities) into a body that updates \
                             properties: each batch re-reads imported nodes, but not these. \
                             Import the end nodes instead and match the relationship inside, \
                             e.g. `CALL (a, b) {{ MATCH (a)-[r:R]->(b) SET r.x = 1 }}`"
                        ));
                    }
                    other = true;
                }
                Some(_) => other = true,
            }
        }
        if node && other {
            return Err(format!(
                "CALL {{ … }} IN TRANSACTIONS imports `{name}`, which holds nodes in some rows \
                 and other values in others"
            ));
        }
        out.push(InTransactionsImport {
            name: name.clone(),
            node,
            nullable,
        });
    }
    Ok(out)
}

/// Committed progress of one statement.
#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct Totals {
    pub batches: u64,
    pub rows: u64,
    pub nodes_created: u64,
    pub edges_created: u64,
    pub nodes_deleted: u64,
    pub edges_deleted: u64,
    pub properties_set: u64,
}

impl Totals {
    fn add(&mut self, rows: usize, o: &WriteOutcome) {
        self.batches += 1;
        self.rows += rows as u64;
        self.nodes_created += o.nodes_created;
        self.edges_created += o.edges_created;
        self.nodes_deleted += o.nodes_deleted;
        self.edges_deleted += o.edges_deleted;
        self.properties_set += o.properties_set;
    }

    pub(crate) fn as_outcome(&self) -> WriteOutcome {
        WriteOutcome {
            nodes_created: self.nodes_created,
            edges_created: self.edges_created,
            nodes_deleted: self.nodes_deleted,
            edges_deleted: self.edges_deleted,
            properties_set: self.properties_set,
            ..Default::default()
        }
    }

    fn json(&self, batch_rows: usize) -> serde_json::Value {
        serde_json::json!({
            "committed_batches": self.batches,
            "committed_rows": self.rows,
            "batch_rows": batch_rows,
        })
    }
}

/// Why a statement stopped before its last batch.
pub(crate) enum Stop<E> {
    /// A batch failed; `E` is its error.
    Failed(E),
    /// The caller's [`keep_going`](run_batches) check said stop (client
    /// cancel, request time budget).
    Stopped(&'static str),
}

/// What phase 1 handed to phase 2.
pub(crate) struct Driven {
    plan: LogicalPlan,
    rows: Vec<Row>,
    imports: Vec<InTransactionsImport>,
}

/// The driving query's plan (`None`: one empty row, no read).
pub(crate) fn outer_plan(
    prepared: &Prepared,
    catalog: &StatsCatalog,
) -> Result<Option<LogicalPlan>, namidb_query::LowerError> {
    prepared
        .outer
        .as_ref()
        .map(|q| namidb_query::plan(q, catalog))
        .transpose()
}

/// Phase 1 → 2 hand-off: classify the imports and build the batch plan.
pub(crate) fn drive(
    prepared: &Prepared,
    rows: Vec<Row>,
    catalog: &StatsCatalog,
) -> Result<Driven, String> {
    if rows.len() > max_outer_rows() {
        return Err(format!(
            "the query driving CALL {{ … }} IN TRANSACTIONS produced more than {} rows; narrow \
             it (or raise NAMIDB_IN_TRANSACTIONS_MAX_ROWS)",
            max_outer_rows()
        ));
    }
    let imports = classify_imports(prepared, &rows)?;
    let plan =
        lower_in_transactions_batch(&prepared.call, &imports).map_err(|e| e.message.clone())?;
    Ok(Driven {
        plan: namidb_query::optimize(plan, catalog),
        rows,
        imports,
    })
}

/// The driving rows of a statement whose CALL is its first clause.
pub(crate) fn single_empty_row() -> Vec<Row> {
    vec![Row::new()]
}

/// Phase 2: run the body batch by batch through `write` (one write
/// statement per batch). Before each batch after the first, `keep_going`
/// gets the longest batch so far and may stop the statement.
pub(crate) async fn run_batches<E, F, Fut>(
    prepared: &Prepared,
    driven: Driven,
    params: &Params,
    mut write: F,
    mut keep_going: impl FnMut(Duration) -> Result<(), &'static str>,
) -> Result<Totals, (Totals, Stop<E>)>
where
    F: FnMut(LogicalPlan, Params) -> Fut,
    Fut: Future<Output = Result<WriteOutcome, E>>,
{
    STATEMENTS.fetch_add(1, Ordering::Relaxed);
    let Driven {
        plan,
        rows,
        imports,
    } = driven;
    let mut base = Params::new();
    for name in &prepared.body_params {
        if let Some(v) = params.get(name) {
            base.insert(name.clone(), v.clone());
        }
    }
    let mut totals = Totals::default();
    let mut longest = Duration::ZERO;
    let mut rows = rows.into_iter().peekable();
    while rows.peek().is_some() {
        if totals.batches > 0 {
            if let Err(why) = keep_going(longest) {
                FAILED.fetch_add(1, Ordering::Relaxed);
                return Err((totals, Stop::Stopped(why)));
            }
        }
        let batch: Vec<RuntimeValue> = rows
            .by_ref()
            .take(prepared.batch_rows)
            .map(|row| batch_row(row, &imports))
            .collect();
        let count = batch.len();
        let mut batch_params = base.clone();
        batch_params.insert(
            IN_TRANSACTIONS_ROWS_PARAM.to_string(),
            RuntimeValue::List(batch),
        );
        let started = Instant::now();
        match write(plan.clone(), batch_params).await {
            Ok(outcome) => {
                totals.add(count, &outcome);
                BATCHES.fetch_add(1, Ordering::Relaxed);
                ROWS.fetch_add(count as u64, Ordering::Relaxed);
            }
            Err(e) => {
                FAILED.fetch_add(1, Ordering::Relaxed);
                return Err((totals, Stop::Failed(e)));
            }
        }
        longest = longest.max(started.elapsed());
    }
    Ok(totals)
}

/// One outer row as the batch plan reads it: a map of the imports, a node
/// as its element id (the batch re-reads it).
fn batch_row(mut row: Row, imports: &[InTransactionsImport]) -> RuntimeValue {
    let mut map = std::collections::BTreeMap::new();
    for import in imports {
        let value = row
            .bindings
            .remove(&import.name)
            .unwrap_or(RuntimeValue::Null);
        let value = match value {
            RuntimeValue::Node(n) if import.node => RuntimeValue::String(n.id.to_string()),
            other => other,
        };
        map.insert(import.name.clone(), value);
    }
    RuntimeValue::Map(map)
}

/// The HTTP request-time check between batches: stop when the next batch
/// (estimated as the longest so far, doubled, plus a margin) would run past
/// the request ceiling, or when the client / an operator cancelled.
pub(crate) fn http_keep_going(
    started: Instant,
    ceiling: Duration,
) -> impl FnMut(Duration) -> Result<(), &'static str> {
    move |longest| {
        if namidb_storage::cancel::current_cancel_flag()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
        {
            return Err("the statement was cancelled");
        }
        if !ceiling.is_zero() {
            let needed = longest.saturating_mul(2) + Duration::from_secs(5);
            if started.elapsed() + needed > ceiling {
                return Err("the next batch could not finish within the HTTP request time limit");
            }
        }
        Ok(())
    }
}

/// HTTP success body: the summed write counters plus the batch progress.
pub(crate) fn http_success(totals: &Totals, prepared: &Prepared) -> Response {
    Json(serde_json::json!({
        "columns": [],
        "rows": [],
        "write_outcome": {
            "nodes_created": totals.nodes_created,
            "edges_created": totals.edges_created,
            "nodes_deleted": totals.nodes_deleted,
            "edges_deleted": totals.edges_deleted,
            "properties_set": totals.properties_set,
        },
        "transactions": totals.json(prepared.batch_rows),
    }))
    .into_response()
}

/// HTTP failure body: the failing batch's own error response, with the
/// committed progress added under `transactions`.
pub(crate) async fn http_failure(
    totals: &Totals,
    prepared: &Prepared,
    stop: Stop<Response>,
) -> Response {
    let mut progress = totals.json(prepared.batch_rows);
    match stop {
        Stop::Failed(response) => {
            progress["failed_batch"] = serde_json::json!(totals.batches);
            let committed = totals.batches > 0;
            crate::multi_statement::with_json_fields(response, |body| {
                body.insert("transactions".into(), progress);
                // 3.8 W6: the committed batches would run again.
                if committed {
                    body.insert("retryable".into(), serde_json::Value::Bool(false));
                }
            })
            .await
        }
        Stop::Stopped(why) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": format!(
                    "CALL {{ … }} IN TRANSACTIONS stopped: {why}; {} batch(es) ({} rows) \
                     committed before it",
                    totals.batches, totals.rows
                ),
                // 3.8 W6: the committed batches would run again.
                "retryable": totals.batches == 0,
                "transactions": progress,
            })),
        )
            .into_response(),
    }
}

/// A client error (400) for a malformed statement.
pub(crate) fn http_bad_request(msg: String) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(crate::ErrorBody { error: msg }),
    )
        .into_response()
}

/// Shared by the HTTP paths: the phase-1 read of the driving query.
pub(crate) struct OuterRead<'a> {
    pub owned: namidb_storage::PinnedSnapshot,
    /// The statistics catalog the driving query was planned against; it
    /// sizes the scan gate's charge ([`crate::scan_needs_permit`]).
    pub catalog: Option<Arc<StatsCatalog>>,
    pub gate: Option<&'a Arc<tokio::sync::Semaphore>>,
    pub memory: &'a Arc<crate::memory::MemoryGovernor>,
    pub query_timeout: Duration,
}

/// Why the driving query produced no rows.
pub(crate) enum OuterError {
    Refused(crate::AdmissionRefused),
    Exec(namidb_query::ExecError),
}

impl OuterError {
    fn http(self, started: Instant) -> Response {
        match self {
            OuterError::Refused(refusal) => {
                crate::admission_refused_observation(started, refusal).response
            }
            OuterError::Exec(e) => {
                crate::exec_failure_response("CALL { … } IN TRANSACTIONS driving query failed", &e)
            }
        }
    }
}

/// Run the driving query as a read (admission, memory budget, read
/// deadline, isolated thread) and return its rows with the budget that
/// charged them; the caller keeps the budget until the batches are done.
pub(crate) async fn read_outer(
    read: OuterRead<'_>,
    plan: LogicalPlan,
    params: &Params,
) -> Result<(Vec<Row>, Option<Arc<namidb_query::QueryMemoryBudget>>), OuterError> {
    let request =
        crate::RequestAdmission::current_or_now(crate::admission_window(read.query_timeout));
    let admission = Arc::new(
        crate::acquire_read_admission_for_statement(
            &plan,
            None,
            read.gate,
            Some(read.memory),
            request.deadline,
            read.catalog.as_deref(),
        )
        .await
        .map_err(OuterError::Refused)?,
    );
    let budget = read.memory.query_budget();
    let plan = Arc::new(plan);
    let owned = read.owned;
    let rows =
        crate::isolate::run_read_isolated_until(request.query_deadline(read.query_timeout), {
            let plan = Arc::clone(&plan);
            let budget = budget.clone();
            let deadline = request.query_deadline(read.query_timeout);
            let params = params.clone();
            async move {
                let _admission = admission;
                let snap = owned.borrow();
                namidb_query::with_query_memory(
                    budget,
                    namidb_query::execute_with_limits(&plan, &snap, &params, deadline, None),
                )
                .await
            }
        })
        .await
        .map_err(OuterError::Exec)?;
    Ok((rows, budget))
}

impl Driven {
    /// The per-batch plan (for authorization and result fields).
    pub(crate) fn batch_plan(&self) -> &LogicalPlan {
        &self.plan
    }
}

fn forbidden(msg: String) -> Response {
    (StatusCode::FORBIDDEN, Json(crate::ErrorBody { error: msg })).into_response()
}

fn observed(started: Instant, ok: bool, response: Response) -> crate::ObservedQuery {
    crate::ObservedQuery {
        kind: Some(crate::QueryKind::Write),
        ok,
        elapsed: started.elapsed(),
        response,
    }
}

/// Both HTTP flavours: what differs is where the snapshot, the gates and
/// the write section come from.
pub(crate) trait HttpHost {
    fn namespace(&self) -> &str;
    fn authz(&self) -> &Arc<dyn crate::authz::AuthzHook>;
    fn writer_health(&self) -> &Arc<crate::recovery::WriterHealth>;
    fn snapshot(&self) -> namidb_storage::PinnedSnapshot;
    fn catalog(&self, owned: &namidb_storage::PinnedSnapshot) -> Arc<StatsCatalog>;
    fn outer_read(&self, owned: namidb_storage::PinnedSnapshot) -> OuterRead<'_>;
    fn write_batch(
        &self,
        plan: LogicalPlan,
        params: Params,
    ) -> impl Future<Output = Result<WriteOutcome, Response>> + Send;
}

/// Run a prepared IN TRANSACTIONS statement over HTTP.
pub(crate) async fn run_http<H: HttpHost>(
    host: &H,
    prepared: Result<Prepared, String>,
    params: &Params,
    principal: &crate::auth::Principal,
    started: Instant,
) -> crate::ObservedQuery {
    let prepared = match prepared {
        Ok(p) => p,
        Err(msg) => {
            return crate::ObservedQuery {
                kind: None,
                ok: false,
                elapsed: started.elapsed(),
                response: http_bad_request(msg),
            }
        }
    };
    if !principal.allows_write() {
        return observed(
            started,
            false,
            forbidden("this token is read-only; write queries are forbidden".into()),
        );
    }
    if let Some(rejection) = crate::write_intake_rejection(host.writer_health()) {
        return observed(started, false, rejection);
    }
    let owned = host.snapshot();
    let catalog = host.catalog(&owned);
    let outer = match outer_plan(&prepared, &catalog) {
        Ok(plan) => plan,
        Err(e) => return observed(started, false, crate::plan_error_response(&e)),
    };
    let (rows, _outer_budget) = match outer {
        Some(plan) => {
            if plan.contains_write() {
                return observed(
                    started,
                    false,
                    http_bad_request(
                        "the clauses before CALL { … } IN TRANSACTIONS must not write; move \
                         the writes into the subquery"
                            .into(),
                    ),
                );
            }
            if let Err(denied) = host.authz().check(principal, host.namespace(), &plan).await {
                return observed(started, false, forbidden(denied.to_string()));
            }
            match read_outer(host.outer_read(owned), plan, params).await {
                Ok(read) => read,
                Err(e) => return observed(started, false, e.http(started)),
            }
        }
        None => (single_empty_row(), None),
    };
    let driven = match drive(&prepared, rows, &catalog) {
        Ok(driven) => driven,
        Err(msg) => return observed(started, false, http_bad_request(msg)),
    };
    if let Err(denied) = host
        .authz()
        .check(principal, host.namespace(), driven.batch_plan())
        .await
    {
        return observed(started, false, forbidden(denied.to_string()));
    }
    let result = run_batches(
        &prepared,
        driven,
        params,
        |plan, params| host.write_batch(plan, params),
        http_keep_going(started, crate::http_request_timeout()),
    )
    .await;
    match result {
        Ok(totals) => observed(started, true, http_success(&totals, &prepared)),
        Err((totals, stop)) => {
            observed(started, false, http_failure(&totals, &prepared, stop).await)
        }
    }
}

impl HttpHost for crate::AppState {
    fn namespace(&self) -> &str {
        &self.namespace
    }
    fn authz(&self) -> &Arc<dyn crate::authz::AuthzHook> {
        &self.authz
    }
    fn writer_health(&self) -> &Arc<crate::recovery::WriterHealth> {
        &self.writer_health
    }
    fn snapshot(&self) -> namidb_storage::PinnedSnapshot {
        self.snapshot.load()
    }
    fn catalog(&self, owned: &namidb_storage::PinnedSnapshot) -> Arc<StatsCatalog> {
        self.catalog_for(&owned.manifest().manifest)
    }
    fn outer_read(&self, owned: namidb_storage::PinnedSnapshot) -> OuterRead<'_> {
        let catalog = self.catalog(&owned);
        OuterRead {
            owned,
            catalog: Some(catalog),
            gate: self.query_gate.as_ref(),
            memory: &self.memory,
            query_timeout: self.query_timeout,
        }
    }
    async fn write_batch(
        &self,
        plan: LogicalPlan,
        params: Params,
    ) -> Result<WriteOutcome, Response> {
        let writer = if crate::http_write_wait_in_handler() {
            match self
                .lock_writer_owned_for_write(crate::WriterLockKind::Http)
                .await
            {
                Some(writer) => Some(writer),
                None => {
                    return Err(crate::write_refusal_response(
                        &self.snapshot,
                        self.write_hard_stall_l0,
                        &self.compaction_scheduler,
                    ))
                }
            }
        } else {
            None
        };
        // Shielded from handler drop like any HTTP write: the batch reaches
        // a definite outcome even if the client leaves mid-commit.
        let cancel_flag = namidb_storage::cancel::current_cancel_flag();
        let state = self.clone();
        // 3.6 fw2 + fcy: each batch is its own transaction under the
        // engine write timeout.
        let write_timeout = state.write_timeout;
        // `spawn_write_section`: the batch carries its statement's
        // foreground count (second pass of rW45-3).
        let section = crate::spawn_write_section(async move {
            // Boxed: the write section's state machine is large, and this
            // task must not carry it inline (it is built and moved on the
            // stack of the thread that spawns it).
            let section = Box::pin(crate::run_write_section(
                state,
                plan,
                params,
                writer,
                write_timeout,
            ));
            match cancel_flag {
                Some(flag) => namidb_storage::cancel::with_cancel_flag(flag, section).await,
                None => section.await,
            }
        });
        match section.await {
            Ok(crate::WriteSection::Done { result, stall, .. }) => {
                if let Some(delay) = stall {
                    tokio::time::sleep(delay).await;
                }
                result.map_err(|f| {
                    crate::exec_failure_response("write execution failed", f.as_exec())
                })
            }
            Ok(crate::WriteSection::Busy) => Err(crate::write_refusal_response(
                &self.snapshot,
                self.write_hard_stall_l0,
                &self.compaction_scheduler,
            )),
            Err(join_error) => Err(crate::exec_failure_response(
                "write execution failed",
                &namidb_query::ExecError::Runtime(format!(
                    "write section task failed: {join_error}"
                )),
            )),
        }
    }
}

/// The multi-tenant host: one namespace of the shared server.
pub(crate) struct MultiHost<'a> {
    pub ns: &'a Arc<crate::registry::NamespaceState>,
    pub shared: &'a crate::SharedAppState,
    pub started: Instant,
}

impl HttpHost for MultiHost<'_> {
    fn namespace(&self) -> &str {
        &self.ns.namespace
    }
    fn authz(&self) -> &Arc<dyn crate::authz::AuthzHook> {
        &self.shared.authz
    }
    fn writer_health(&self) -> &Arc<crate::recovery::WriterHealth> {
        &self.ns.writer_health
    }
    fn snapshot(&self) -> namidb_storage::PinnedSnapshot {
        self.ns.snapshot.load()
    }
    fn catalog(&self, owned: &namidb_storage::PinnedSnapshot) -> Arc<StatsCatalog> {
        self.ns.catalog_for(&owned.manifest().manifest)
    }
    fn outer_read(&self, owned: namidb_storage::PinnedSnapshot) -> OuterRead<'_> {
        let catalog = self.catalog(&owned);
        OuterRead {
            owned,
            catalog: Some(catalog),
            gate: self.ns.query_gate.as_ref(),
            memory: &self.shared.memory,
            query_timeout: self.shared.query_timeout,
        }
    }
    async fn write_batch(
        &self,
        plan: LogicalPlan,
        params: Params,
    ) -> Result<WriteOutcome, Response> {
        let writer = if crate::http_write_wait_in_handler() {
            match crate::lock_namespace_writer_for_write(self.ns, self.shared).await {
                Some(writer) => Some(writer),
                None => {
                    return Err(crate::write_refusal_response(
                        &self.ns.snapshot,
                        self.shared.write_hard_stall_l0,
                        &self.ns.compaction_scheduler,
                    ))
                }
            }
        } else {
            None
        };
        let cancel_flag = namidb_storage::cancel::current_cancel_flag();
        let ns = Arc::clone(self.ns);
        let shared = self.shared.clone();
        // 3.6 fw2 + fcy: each batch is its own transaction under the
        // engine write timeout.
        let write_timeout = shared.write_timeout;
        // `spawn_write_section`: the batch carries its statement's
        // foreground count (second pass of rW45-3).
        let section = crate::spawn_write_section(async move {
            // Boxed, as in the single-tenant host.
            let section = Box::pin(crate::run_write_section_multi(
                ns,
                shared,
                plan,
                params,
                writer,
                write_timeout,
            ));
            match cancel_flag {
                Some(flag) => namidb_storage::cancel::with_cancel_flag(flag, section).await,
                None => section.await,
            }
        });
        match section.await {
            Ok(crate::WriteSectionMulti::Done { result, stall, .. }) => {
                if let Some(delay) = stall {
                    tokio::time::sleep(delay).await;
                }
                result.map_err(|f| {
                    crate::exec_failure_response("write execution failed", f.as_exec())
                })
            }
            Ok(crate::WriteSectionMulti::Busy) => Err(crate::write_refusal_response(
                &self.ns.snapshot,
                self.shared.write_hard_stall_l0,
                &self.ns.compaction_scheduler,
            )),
            Ok(crate::WriteSectionMulti::Retired) => {
                Err(crate::namespace_retired_observation(self.started).response)
            }
            Err(join_error) => Err(crate::exec_failure_response(
                "write execution failed",
                &namidb_query::ExecError::Runtime(format!(
                    "write section task failed: {join_error}"
                )),
            )),
        }
    }
}

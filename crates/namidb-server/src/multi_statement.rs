//! 3.6 fcy: several statements in one HTTP request.
//!
//! `POST /v0/cypher` accepts, besides the single form
//! `{"query": "...", "params": {...}}`, a list:
//!
//! ```json
//! {"statements": [
//!     {"query": "CREATE CONSTRAINT FOR (n:A) REQUIRE n.k IS UNIQUE"},
//!     {"query": "UNWIND $rows AS r CREATE (:A {k: r})", "params": {"rows": [1, 2]}},
//!     "MATCH (n:A) RETURN count(n) AS n"
//! ],
//!  "params": {...}}
//! ```
//!
//! Each entry is a statement object (`query` or `statement`, with optional
//! `params` / `parameters`) or a bare string. An entry without its own
//! parameters uses the top-level `params`. The statements run IN ORDER,
//! each as its own unit exactly as if sent alone (so DDL is allowed and
//! each DDL statement is its own unit); there is no cross-statement
//! transaction. The response is `{"results": [<one single-statement
//! response body per statement>]}`. The first failing statement stops the
//! list: the response carries that statement's own HTTP status and error
//! body, plus `failed_statement` (its 0-based index) and `results` (the
//! bodies of the statements before it, which stay committed).
//!
//! Escape hatch: `NAMIDB_HTTP_MULTI_STATEMENTS=0` refuses `statements`
//! (the 3.5.5 server ignored the field and required `query`).

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;

use crate::CypherRequest;

static REQUESTS: AtomicU64 = AtomicU64::new(0);
static STATEMENTS: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

/// `(requests with a statements list, statements they ran, requests that
/// stopped at a failing statement)` (metrics).
pub fn counters() -> (u64, u64, u64) {
    (
        REQUESTS.load(Ordering::Relaxed),
        STATEMENTS.load(Ordering::Relaxed),
        FAILED.load(Ordering::Relaxed),
    )
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off("NAMIDB_HTTP_MULTI_STATEMENTS"))
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

/// `NAMIDB_HTTP_MAX_STATEMENTS` (default 1000).
fn max_statements() -> usize {
    static VALUE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| env_usize("NAMIDB_HTTP_MAX_STATEMENTS", 1000))
}

/// `NAMIDB_HTTP_MULTI_RESPONSE_MAX_BYTES` (default 64 MiB): the combined
/// size of the per-statement bodies one response may hold.
fn max_response_bytes() -> usize {
    static VALUE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| env_usize("NAMIDB_HTTP_MULTI_RESPONSE_MAX_BYTES", 64 << 20))
}

/// The `/v0/cypher` request body: the single form or a statement list.
#[derive(Deserialize)]
pub(crate) struct CypherEnvelope {
    #[serde(default, alias = "statement")]
    query: Option<String>,
    #[serde(default, alias = "parameters")]
    params: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    statements: Option<Vec<StatementItem>>,
    /// 3.6 fw2: per-request statement timeout (ms); in a list, the default
    /// of every statement that does not carry its own.
    #[serde(default)]
    timeout_ms: Option<u64>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StatementItem {
    Text(String),
    Full {
        #[serde(alias = "statement")]
        query: String,
        #[serde(default, alias = "parameters")]
        params: Option<serde_json::Map<String, serde_json::Value>>,
        #[serde(default)]
        timeout_ms: Option<u64>,
    },
}

pub(crate) enum Requests {
    One(CypherRequest),
    Many(Vec<CypherRequest>),
}

fn error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({ "error": msg.into() }))).into_response()
}

impl CypherEnvelope {
    #[allow(clippy::result_large_err)] // the Err is the finished HTTP response
    pub(crate) fn split(self) -> Result<Requests, Response> {
        let defaults = self.params.unwrap_or_default();
        // Off: the 3.5.5 shape exactly (`statements` ignored next to `query`).
        let statements = if enabled() {
            self.statements
        } else {
            self.statements.filter(|_| self.query.is_none())
        };
        match (self.query, statements) {
            (Some(query), None) => Ok(Requests::One(CypherRequest {
                query,
                params: defaults,
                timeout_ms: self.timeout_ms,
            })),
            (None, Some(list)) => {
                if !enabled() {
                    return Err(error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "this server does not accept `statements` \
                         (NAMIDB_HTTP_MULTI_STATEMENTS=0); send one `query`",
                    ));
                }
                if list.is_empty() {
                    return Err(error(
                        StatusCode::BAD_REQUEST,
                        "`statements` must hold at least one statement",
                    ));
                }
                if list.len() > max_statements() {
                    return Err(error(
                        StatusCode::BAD_REQUEST,
                        format!(
                            "`statements` holds {} statements; the limit is {} per request",
                            list.len(),
                            max_statements()
                        ),
                    ));
                }
                Ok(Requests::Many(
                    list.into_iter()
                        .map(|item| match item {
                            StatementItem::Text(query) => CypherRequest {
                                query,
                                params: defaults.clone(),
                                timeout_ms: self.timeout_ms,
                            },
                            StatementItem::Full {
                                query,
                                params,
                                timeout_ms,
                            } => CypherRequest {
                                query,
                                params: params.unwrap_or_else(|| defaults.clone()),
                                timeout_ms: timeout_ms.or(self.timeout_ms),
                            },
                        })
                        .collect(),
                ))
            }
            (Some(_), Some(_)) => Err(error(
                StatusCode::BAD_REQUEST,
                "send either `query` or `statements`, not both",
            )),
            (None, None) => Err(error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "missing field `query` (or `statements`)",
            )),
        }
    }
}

/// Read `response`'s JSON body (an object; anything else is wrapped as
/// `{"error": <text>}`), let `edit` add fields, and rebuild it with the
/// same status and headers.
pub(crate) async fn with_json_fields(
    response: Response,
    edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>),
) -> Response {
    let (mut parts, body) = response.into_parts();
    let bytes = axum::body::to_bytes(body, usize::MAX)
        .await
        .unwrap_or_default();
    let mut object = json_object(&bytes);
    edit(&mut object);
    parts.headers.remove(header::CONTENT_LENGTH);
    parts.headers.insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    let body = serde_json::to_vec(&serde_json::Value::Object(object)).unwrap_or_default();
    Response::from_parts(parts, Body::from(body))
}

fn json_object(bytes: &[u8]) -> serde_json::Map<String, serde_json::Value> {
    match serde_json::from_slice::<serde_json::Value>(bytes) {
        Ok(serde_json::Value::Object(map)) => map,
        Ok(other) => {
            let mut map = serde_json::Map::new();
            map.insert("error".into(), other);
            map
        }
        Err(_) => {
            let mut map = serde_json::Map::new();
            map.insert(
                "error".into(),
                serde_json::Value::String(String::from_utf8_lossy(bytes).into_owned()),
            );
            map
        }
    }
}

/// Run `requests` in order through `run_one` (the single-statement handler
/// body) and assemble the combined response (see the module docs).
pub(crate) async fn run<F, Fut>(requests: Vec<CypherRequest>, mut run_one: F) -> Response
where
    F: FnMut(CypherRequest) -> Fut,
    Fut: Future<Output = Response>,
{
    REQUESTS.fetch_add(1, Ordering::Relaxed);
    let started = Instant::now();
    let ceiling = crate::http_request_timeout();
    let mut results: Vec<serde_json::Value> = Vec::with_capacity(requests.len());
    let mut bytes_left = max_response_bytes();
    // 3.6 p2: a statement list answers with the version its last
    // successful statement reflected (every statement's version is
    // monotone, so the last one is the highest).
    let mut last_version: Option<axum::http::HeaderValue> = None;
    let stop = |status: StatusCode, index: usize, msg: String, results: Vec<serde_json::Value>| {
        FAILED.fetch_add(1, Ordering::Relaxed);
        (
            status,
            Json(serde_json::json!({
                "error": msg,
                "failed_statement": index,
                "results": results,
            })),
        )
            .into_response()
    };
    for (index, request) in requests.into_iter().enumerate() {
        if index > 0 {
            if namidb_storage::cancel::current_cancel_flag()
                .is_some_and(|f| f.load(Ordering::Relaxed))
            {
                return stop(
                    StatusCode::SERVICE_UNAVAILABLE,
                    index,
                    format!("cancelled before statement {index}; the statements before it ran"),
                    results,
                );
            }
            // Leave the request ceiling room for the statement's own
            // outcome instead of starting it and being cut with a 408.
            if !ceiling.is_zero() && started.elapsed() + Duration::from_secs(5) > ceiling {
                return stop(
                    StatusCode::SERVICE_UNAVAILABLE,
                    index,
                    format!(
                        "the HTTP request time limit is nearly spent; statement {index} was \
                         not started (the statements before it ran)"
                    ),
                    results,
                );
            }
        }
        STATEMENTS.fetch_add(1, Ordering::Relaxed);
        let response = run_one(request).await;
        let status = response.status();
        if !status.is_success() {
            FAILED.fetch_add(1, Ordering::Relaxed);
            return with_json_fields(response, |body| {
                body.insert("failed_statement".into(), serde_json::json!(index));
                body.insert("results".into(), serde_json::Value::Array(results));
            })
            .await;
        }
        if let Some(v) = response.headers().get(crate::version_token::VERSION_HEADER) {
            last_version = Some(v.clone());
        }
        let body = match axum::body::to_bytes(response.into_body(), bytes_left).await {
            Ok(body) => body,
            Err(_) => {
                return stop(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    index,
                    format!(
                        "the combined response would exceed {} bytes at statement {index} \
                         (it ran; its result is not returned); split the request",
                        max_response_bytes()
                    ),
                    results,
                );
            }
        };
        bytes_left = bytes_left.saturating_sub(body.len());
        results.push(
            serde_json::from_slice(&body)
                .unwrap_or_else(|_| serde_json::Value::Object(json_object(&body))),
        );
    }
    let mut response = Json(serde_json::json!({ "results": results })).into_response();
    if let Some(v) = last_version {
        response
            .headers_mut()
            .insert(crate::version_token::VERSION_HEADER, v);
    }
    response
}

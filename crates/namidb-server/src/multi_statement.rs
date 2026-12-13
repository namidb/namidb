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
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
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
    params: Option<crate::json_params::ParamMap>,
    #[serde(default)]
    statements: Option<Vec<StatementItem>>,
    /// 3.6 fw2: per-request statement timeout (ms); in a list, the default
    /// of every statement that does not carry its own.
    #[serde(default)]
    timeout_ms: Option<u64>,
    /// 3.8 S10: ask for the statement's CPU and waits in a response header
    /// (single statements; ignored in a list).
    #[serde(default)]
    stats: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StatementItem {
    Text(String),
    Full {
        #[serde(alias = "statement")]
        query: String,
        #[serde(default, alias = "parameters")]
        params: Option<crate::json_params::ParamMap>,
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
        // One parsed tree, shared by every statement that uses it (3.6
        // review: a deep copy per statement, all alive at once, let a small
        // request ask for statements x params bytes before any admission).
        let defaults = Arc::new(self.params.unwrap_or_default());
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
                stats: self.stats,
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
                                params: Arc::clone(&defaults),
                                timeout_ms: self.timeout_ms,
                                stats: false,
                            },
                            StatementItem::Full {
                                query,
                                params,
                                timeout_ms,
                            } => CypherRequest {
                                query,
                                params: params.map_or_else(|| Arc::clone(&defaults), Arc::new),
                                timeout_ms: timeout_ms.or(self.timeout_ms),
                                stats: false,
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
    // 3.8 W6: an edit that made the answer not retryable takes its
    // Retry-After away too.
    if object.get("retryable") == Some(&serde_json::Value::Bool(false)) {
        object.remove("retry_after_ms");
        parts.headers.remove(header::RETRY_AFTER);
    }
    // rW67-1: an error answer is completed here with what the edit decided,
    // and the response layer leaves it alone.
    let error = parts.status.as_u16() >= 400;
    crate::refusal::normalize_decided(&mut object, &mut parts.headers, parts.status);
    parts.headers.remove(header::CONTENT_LENGTH);
    parts.headers.insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    let body = serde_json::to_vec(&serde_json::Value::Object(object)).unwrap_or_default();
    let mut response = Response::from_parts(parts, Body::from(body));
    if error {
        crate::refusal::mark_normalized(&mut response);
    }
    response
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

/// `object` with a `"results"` array of the raw JSON `results` (each one
/// a complete JSON value) appended, as a response body. The
/// per-statement bodies are spliced as bytes, never re-parsed (3.6 review:
/// a re-parsed `serde_json` tree is tens of times its wire size and no
/// budget counted it).
fn body_with_results(
    mut object: serde_json::Map<String, serde_json::Value>,
    results: Vec<Bytes>,
) -> Body {
    object.remove("results");
    let head =
        serde_json::to_vec(&serde_json::Value::Object(object)).unwrap_or_else(|_| b"{}".to_vec());
    // `head` is `{...}`: reopen it.
    let mut open = head[..head.len() - 1].to_vec();
    if head.len() > 2 {
        open.push(b',');
    }
    open.extend_from_slice(b"\"results\":[");
    // Sized once (pages are touched as they are written) and each body is
    // freed once copied, so the resident peak stays near one copy.
    let total = open.len() + results.iter().map(|r| r.len() + 1).sum::<usize>() + 2;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&open);
    drop(open);
    for (i, result) in results.into_iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(&result);
    }
    out.extend_from_slice(b"]}");
    Body::from(out)
}

fn json_response(
    status: StatusCode,
    mut object: serde_json::Map<String, serde_json::Value>,
    results: Vec<Bytes>,
) -> Response {
    let mut headers = axum::http::HeaderMap::new();
    let error = status.as_u16() >= 400;
    if error {
        // rW67-1: complete the error object here, so the response layer
        // never has to buffer (and could never drop) the results after it.
        crate::refusal::normalize_decided(&mut object, &mut headers, status);
    }
    let mut response = Response::new(body_with_results(object, results));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    if error {
        crate::refusal::mark_normalized(&mut response);
    }
    response
}

/// A statement's body as one complete JSON value, kept as bytes: checked
/// without building a tree, and wrapped as `{"error": <text>}` only when it
/// is not JSON at all.
fn raw_json(body: Bytes) -> Bytes {
    if serde_json::from_slice::<serde::de::IgnoredAny>(&body).is_ok() {
        body
    } else {
        Bytes::from(
            serde_json::to_vec(&serde_json::Value::Object(json_object(&body))).unwrap_or_default(),
        )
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
    let mut results: Vec<Bytes> = Vec::with_capacity(requests.len());
    let mut bytes_left = max_response_bytes();
    // 3.6 p2: a statement list answers with the version its last
    // successful statement reflected (every statement's version is
    // monotone, so the last one is the highest).
    let mut last_version: Option<axum::http::HeaderValue> = None;
    let stop = |status: StatusCode, index: usize, msg: String, results: Vec<Bytes>| {
        FAILED.fetch_add(1, Ordering::Relaxed);
        let mut object = serde_json::Map::new();
        object.insert("error".into(), serde_json::Value::String(msg));
        object.insert("failed_statement".into(), serde_json::json!(index));
        // 3.8 W6: once a statement ran, the list as a whole is not safe to
        // send again (the refusal contract's `retryable`).
        if index > 0 {
            object.insert("retryable".into(), serde_json::Value::Bool(false));
        }
        json_response(status, object, results)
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
        // rQ911-3: a later statement's intake starts here, not at the
        // request's arrival (which would count every statement before it).
        let response = if index == 0 {
            run_one(request).await
        } else {
            crate::statement_overhead::with_intake_from(Instant::now(), run_one(request)).await
        };
        let status = response.status();
        if !status.is_success() {
            FAILED.fetch_add(1, Ordering::Relaxed);
            let (mut parts, body) = response.into_parts();
            let bytes = axum::body::to_bytes(body, usize::MAX)
                .await
                .unwrap_or_default();
            let mut object = json_object(&bytes);
            object.insert("failed_statement".into(), serde_json::json!(index));
            // 3.8 W6: the statements before this one ran, so the list is not
            // safe to send again, whatever this statement's own refusal said.
            if index > 0 {
                object.insert("retryable".into(), serde_json::Value::Bool(false));
                object.remove("retry_after_ms");
                parts.headers.remove(header::RETRY_AFTER);
            }
            // rW67-1: decided here, results and all; the layer leaves it.
            crate::refusal::normalize_decided(&mut object, &mut parts.headers, status);
            parts.headers.remove(header::CONTENT_LENGTH);
            parts.headers.insert(
                header::CONTENT_TYPE,
                header::HeaderValue::from_static("application/json"),
            );
            let mut response = Response::from_parts(parts, body_with_results(object, results));
            crate::refusal::mark_normalized(&mut response);
            return response;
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
        results.push(raw_json(body));
    }
    let mut response = json_response(StatusCode::OK, serde_json::Map::new(), results);
    if let Some(v) = last_version {
        response
            .headers_mut()
            .insert(crate::version_token::VERSION_HEADER, v);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request_with(id: usize) -> CypherRequest {
        CypherRequest {
            query: format!("RETURN {id}"),
            params: Arc::new(crate::json_params::ParamMap::default()),
            timeout_ms: None,
            stats: false,
        }
    }

    async fn body_json(response: Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).expect("combined body is JSON")
    }

    /// rQ911-3: the first statement's intake counts from the request's
    /// arrival, every later one's from where the list hands it over.
    #[tokio::test]
    async fn later_statements_count_their_intake_from_the_hand_over() {
        let arrived = Instant::now() - Duration::from_secs(60);
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let response = run(
            vec![request_with(0), request_with(1), request_with(2)],
            |_req| {
                let seen = Arc::clone(&seen);
                async move {
                    let from = crate::statement_overhead::intake_from(arrived);
                    seen.lock().unwrap().push((from, Instant::now()));
                    // Each statement takes a while, as a real one would.
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    Json(serde_json::json!({"columns": [], "rows": []})).into_response()
                }
            },
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 3);
        assert_eq!(
            seen[0].0, arrived,
            "the first statement: the request's arrival"
        );
        for i in 1..3 {
            let (from, started) = seen[i];
            // The statement before it took at least 20 ms: none of that is
            // this statement's intake.
            assert!(
                from >= seen[i - 1].1 + Duration::from_millis(20),
                "statement {i} counts from after the one before"
            );
            assert!(started >= from);
        }
    }

    /// SRV-1: the top-level params are parsed once and shared by every
    /// statement that uses them, never deep-copied per statement.
    #[test]
    fn statement_list_shares_top_level_params() {
        let rows: Vec<serde_json::Value> =
            (0..2_000).map(|i| serde_json::json!({ "a": i })).collect();
        let statements: Vec<serde_json::Value> = (0..1_000)
            .map(|i| {
                if i % 2 == 0 {
                    serde_json::json!("RETURN 1")
                } else {
                    serde_json::json!({ "query": "RETURN 2" })
                }
            })
            .collect();
        let envelope: CypherEnvelope = serde_json::from_value(serde_json::json!({
            "params": { "rows": rows },
            "statements": statements,
        }))
        .unwrap();
        let Ok(Requests::Many(requests)) = envelope.split() else {
            panic!("expected a statement list");
        };
        assert_eq!(requests.len(), 1_000);
        let first = &requests[0].params;
        assert_eq!(
            first.get_json("rows").unwrap().as_array().unwrap().len(),
            2_000
        );
        for request in &requests {
            assert!(
                Arc::ptr_eq(first, &request.params),
                "a statement got its own deep copy of the top-level params"
            );
        }
        assert_eq!(Arc::strong_count(first), 1_000);
    }

    #[test]
    fn statement_own_params_override_the_defaults() {
        let envelope: CypherEnvelope = serde_json::from_value(serde_json::json!({
            "params": { "x": 1 },
            "statements": [ "RETURN $x", { "query": "RETURN $x", "params": { "x": 2 } } ],
        }))
        .unwrap();
        let Ok(Requests::Many(requests)) = envelope.split() else {
            panic!("expected a statement list");
        };
        assert_eq!(requests[0].params.get_json("x").unwrap(), 1);
        assert_eq!(requests[1].params.get_json("x").unwrap(), 2);
    }

    /// SRV-2: the bodies are spliced as raw bytes into one valid JSON
    /// response, in order, and a body that is not JSON is wrapped.
    #[tokio::test]
    async fn results_are_spliced_in_order() {
        let requests = (0..3).map(request_with).collect();
        let mut n = 0;
        let response = run(requests, |_req| {
            n += 1;
            let i = n;
            async move {
                if i == 2 {
                    (StatusCode::OK, "not json").into_response()
                } else {
                    Json(serde_json::json!({ "columns": ["v"], "rows": [{ "v": i }] }))
                        .into_response()
                }
            }
        })
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = body_json(response).await;
        assert_eq!(
            body,
            serde_json::json!({ "results": [
                { "columns": ["v"], "rows": [{ "v": 1 }] },
                { "error": "not json" },
                { "columns": ["v"], "rows": [{ "v": 3 }] },
            ]})
        );
    }

    #[tokio::test]
    async fn failing_statement_keeps_its_status_and_earlier_results() {
        let requests = (0..3).map(request_with).collect();
        let mut n = 0;
        let response = run(requests, |_req| {
            n += 1;
            let i = n;
            async move {
                if i == 2 {
                    (
                        StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({ "error": "boom", "results": "x" })),
                    )
                        .into_response()
                } else {
                    Json(serde_json::json!({ "rows": [i] })).into_response()
                }
            }
        })
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = body_json(response).await;
        assert_eq!(
            body,
            serde_json::json!({
                "error": "boom",
                "failed_statement": 1,
                "results": [ { "rows": [1] } ],
                // 3.8 W6: statement 0 ran, so the list is not resent.
                "retryable": false,
            })
        );
    }

    #[test]
    fn empty_object_head_has_no_stray_comma() {
        let body = body_with_results(serde_json::Map::new(), vec![]);
        let bytes = futures::executor::block_on(axum::body::to_bytes(body, usize::MAX)).unwrap();
        assert_eq!(&bytes[..], b"{\"results\":[]}");
    }
}

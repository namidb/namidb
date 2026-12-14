//! 3.8 W6: the refusal contract table, the executor-error classification
//! and the HTTP normalisation layer.

use super::*;
use axum::body::to_bytes;
use namidb_query::exec::ExecError;
use namidb_storage::Error as E;

fn every_exec_error() -> Vec<(ExecError, &'static str)> {
    vec![
        (ExecError::Timeout, "timeout"),
        (ExecError::Storage(E::Timeout), "timeout"),
        (ExecError::Cancelled, "cancelled"),
        (ExecError::Storage(E::Cancelled), "cancelled"),
        (ExecError::RowCap(10), "row_cap"),
        (
            ExecError::IndexBuilding("building".into()),
            "index_building",
        ),
        (ExecError::Constraint("dup".into()), "constraint"),
        (
            ExecError::Runtime(crate::GROUP_ROWS_DROPPED.into()),
            "write_rolled_back",
        ),
        (ExecError::Runtime("other".into()), "internal_error"),
        (
            ExecError::Storage(E::CacheCapacity {
                index_kind: "vector",
                path: "p".into(),
                required_bytes: 2,
                capacity_bytes: 1,
            }),
            "search_index_cache_capacity",
        ),
        (
            ExecError::Storage(E::QueryWorkspaceExceeded {
                operation: "exact",
                required_bytes: 2,
                capacity_bytes: 1,
            }),
            "search_workspace_capacity",
        ),
        (
            ExecError::Storage(E::SearchQueryTooExpensive {
                index_kind: "full-text",
                measure: "terms",
                value: 2000,
                limit: 1024,
                setting: "NAMIDB_SEARCH_TEXT_MAX_TERMS",
                detail: "too many terms".into(),
            }),
            "query_too_expensive",
        ),
        (
            ExecError::Storage(E::SearchResultLimitExceeded {
                index_kind: "full-text",
                estimated_bytes: 2,
                limit_bytes: 1,
            }),
            "search_result_limit",
        ),
        (
            ExecError::Storage(E::SearchDocumentLimitExceeded {
                operation: "exact",
                document_bytes: 2,
                limit_bytes: 1,
            }),
            "search_document_limit",
        ),
        (
            ExecError::Storage(E::RelationshipLimit {
                cap: 1,
                rel_type: "R".into(),
            }),
            "relationship_limit",
        ),
        (
            ExecError::Storage(E::StagingBacklog {
                staged_bytes: 2,
                cap_bytes: 1,
            }),
            "write_backlog",
        ),
        (
            ExecError::Storage(E::CommitOutcomeUnknown {
                version: 1,
                detail: "d".into(),
            }),
            "commit_outcome_unknown",
        ),
        (
            ExecError::Storage(E::Io(std::io::Error::other("disk"))),
            "storage_error",
        ),
        (
            ExecError::Storage(E::Fenced {
                mine: 1,
                current: 2,
            }),
            "storage_error",
        ),
        (
            ExecError::Storage(E::Corrupted {
                path: "p".into(),
                detail: "d".into(),
            }),
            "internal_error",
        ),
        (ExecError::Storage(E::invariant("x")), "internal_error"),
    ]
}

#[test]
fn codes_are_unique_and_retry_after_follows_retryable() {
    let mut seen = std::collections::BTreeSet::new();
    for row in CONTRACT {
        assert!(seen.insert(row.code), "duplicate code {}", row.code);
        assert_eq!(
            row.retryable,
            !row.default_retry_after.is_zero(),
            "{}: a default Retry-After exactly when retryable",
            row.code
        );
        // Only retryable codes may use a TransientError class (drivers retry
        // those on their own); `cancelled` keeps Neo4j's convention.
        if row.neo4j_code.contains("TransientError") && row.code != "cancelled" {
            assert!(row.retryable, "{} is transient but not retryable", row.code);
        }
        if row.retryable {
            assert!(
                row.neo4j_code.contains("TransientError"),
                "{} is retryable but not transient on Bolt",
                row.code
            );
        }
    }
}

/// Every executor error: status and code from the table, `retryable` and
/// the header together, the Bolt class from the table and the `[code]`
/// tag on refusals.
#[tokio::test]
async fn every_exec_error_follows_the_table_on_both_protocols() {
    for (error, code) in every_exec_error() {
        let refusal = exec_refusal(&error, &ExecContext::default());
        assert_eq!(refusal.code(), code, "{error:?}");
        let row = lookup(code).unwrap();
        assert_eq!(refusal.status(), row.status(), "{error:?}");
        let response = exec_refusal(&error, &ExecContext::default()).into_response();
        assert_eq!(response.status(), row.status());
        assert_eq!(
            response.headers().contains_key(header::RETRY_AFTER),
            row.retryable,
            "{code}: Retry-After iff retryable"
        );
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(body["code"], code);
        assert_eq!(body["retryable"], row.retryable);
        assert_eq!(body["neo4j_code"], row.neo4j_code);
        assert_eq!(body["gql_status"], row.gql_status);
        assert_eq!(
            body.get("retry_after_ms").is_some(),
            row.retryable,
            "{code}"
        );

        let bolt = exec_refusal(&error, &ExecContext::default()).into_bolt();
        assert_eq!(bolt.code(), row.neo4j_code, "{code}: Bolt class");
        assert_eq!(
            bolt.message().starts_with(&format!("[{code}] ")),
            row.bolt_tag,
            "{code}: {}",
            bolt.message()
        );
        assert_eq!(
            bolt.message().contains("retry after "),
            row.retryable,
            "{code}: {}",
            bolt.message()
        );
    }
}

#[test]
fn query_too_expensive_is_a_non_retryable_422_with_the_estimate() {
    let error = ExecError::Storage(E::SearchQueryTooExpensive {
        index_kind: "full-text",
        measure: "terms",
        value: 1100,
        limit: 1024,
        setting: "NAMIDB_SEARCH_TEXT_MAX_TERMS",
        detail: "1100 distinct terms".into(),
    });
    let body = exec_refusal(&error, &ExecContext::default()).body();
    assert_eq!(body["code"], "query_too_expensive");
    assert_eq!(body["retryable"], false);
    assert_eq!(body["gql_status"], "54000");
    assert_eq!(body["details"]["estimate"]["measure"], "terms");
    assert_eq!(body["details"]["estimate"]["value"], 1100);
    assert_eq!(body["details"]["limit"], 1024);
    assert_eq!(body["details"]["setting"], "NAMIDB_SEARCH_TEXT_MAX_TERMS");
    assert_eq!(
        exec_refusal(&error, &ExecContext::default())
            .status()
            .as_u16(),
        422
    );
}

#[test]
fn a_timeout_that_passed_in_a_queue_is_overloaded_not_504() {
    let ctx = ExecContext {
        timing: Some(ReadTiming {
            queued: Duration::from_millis(3),
            executed: Duration::from_millis(1997),
            timeout: Duration::from_secs(2),
        }),
        stop: Some(StopNote {
            kind: StopKind::QueueDeadline,
            what: "search_workspace",
            waited: Duration::from_millis(1500),
        }),
    };
    let refusal = exec_refusal(&ExecError::Timeout, &ctx);
    assert_eq!(refusal.code(), "overloaded");
    assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = refusal.body();
    assert_eq!(body["details"]["reason"], "deadline_in_queue");
    assert_eq!(body["details"]["gate"], "search_workspace");
    assert_eq!(body["details"]["waited_ms"], 1500);
    assert_eq!(body["details"]["timeout_ms"], 2000);
    assert!(body["retry_after_ms"].as_u64().unwrap() >= 1000);
}

#[test]
fn a_timeout_on_a_running_warm_up_build_is_warming_with_its_eta() {
    let ctx = ExecContext {
        timing: None,
        stop: Some(StopNote {
            kind: StopKind::Warming,
            what: "count_seed",
            waited: Duration::from_millis(4200),
        }),
    };
    let refusal = exec_refusal(&ExecError::Timeout, &ctx);
    assert_eq!(refusal.code(), "warming");
    let body = refusal.body();
    assert_eq!(body["details"]["what"], "count_seed");
    assert_eq!(body["details"]["eta_ms"], 4200);
    // Never sooner than the build has already run.
    let after = body["retry_after_ms"].as_u64().unwrap();
    assert!((4200..=5040).contains(&after), "{after}");
    let bolt = exec_refusal(&ExecError::Timeout, &ctx).into_bolt();
    assert_eq!(bolt.code(), TRANSIENT);
    assert!(
        bolt.message().starts_with("[warming] "),
        "{}",
        bolt.message()
    );
}

#[test]
fn a_running_timeout_is_504_with_queue_and_execution_time() {
    let ctx = ExecContext {
        timing: Some(ReadTiming {
            queued: Duration::from_millis(0),
            executed: Duration::from_millis(2001),
            timeout: Duration::from_secs(2),
        }),
        stop: None,
    };
    let refusal = exec_refusal(&ExecError::Timeout, &ctx);
    assert_eq!(refusal.status(), StatusCode::GATEWAY_TIMEOUT);
    assert!(!refusal.retryable());
    let body = refusal.body();
    assert_eq!(body["details"]["queued_ms"], 0);
    assert_eq!(body["details"]["executed_ms"], 2001);
    assert_eq!(body["details"]["timeout_ms"], 2000);
    assert!(body.get("retry_after_ms").is_none());
}

#[test]
fn the_queue_estimate_is_the_drain_time_within_bounds_with_jitter() {
    // 60 queued at 20/s: 3 s, plus at most 20%.
    let estimate = queue_estimate_from(60, Some(20.0));
    assert_eq!(estimate.eta, Some(Duration::from_secs(3)));
    assert!(
        (Duration::from_secs(3)..=Duration::from_millis(3600)).contains(&estimate.retry_after),
        "{estimate:?}"
    );
    // A short queue still waits a second; a long one at most 30 s (+20%).
    assert!(queue_estimate_from(1, Some(1000.0)).retry_after >= Duration::from_secs(1));
    let long = queue_estimate_from(100_000, Some(1.0));
    assert!(long.retry_after <= Duration::from_secs(36), "{long:?}");
    assert!(long.retry_after >= Duration::from_secs(30), "{long:?}");
    // Reads queued and none drained: the slots are held, come back late.
    assert_eq!(
        queue_estimate_from(5, Some(0.0)).eta,
        Some(Duration::from_secs(30))
    );
    // No measurement yet: the old default.
    let unknown = queue_estimate_from(5, None);
    assert_eq!(unknown.eta, None);
    assert!(unknown.retry_after >= Duration::from_secs(2));
}

#[test]
fn the_drain_sampler_averages_completions_per_second() {
    let mut sampler = SAMPLER.lock().unwrap();
    let saved = sampler.take();
    drop(sampler);
    let t0 = Instant::now();
    sample_drain_at(t0, 1_000);
    sample_drain_at(t0 + Duration::from_millis(100), 1_010); // too soon: ignored
    sample_drain_at(t0 + Duration::from_secs(1), 1_100);
    let rate = SAMPLER.lock().unwrap().as_ref().unwrap().rate.unwrap();
    assert!((rate - 100.0).abs() < 1e-6, "{rate}");
    sample_drain_at(t0 + Duration::from_secs(2), 1_100);
    let rate = SAMPLER.lock().unwrap().as_ref().unwrap().rate.unwrap();
    assert!(rate < 100.0 && rate > 0.0, "{rate}");
    *SAMPLER.lock().unwrap() = saved;
}

async fn normalized(response: Response) -> (StatusCode, axum::http::HeaderMap, serde_json::Value) {
    let response = normalize_response(response).await;
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = if bytes.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    (status, headers, body)
}

#[tokio::test]
async fn the_layer_gives_the_timeout_408_a_body_without_retry_after() {
    let (status, headers, body) = normalized(StatusCode::REQUEST_TIMEOUT.into_response()).await;
    assert_eq!(status, StatusCode::REQUEST_TIMEOUT);
    assert_eq!(body["code"], "request_timeout");
    assert_eq!(body["retryable"], false);
    assert!(!headers.contains_key(header::RETRY_AFTER));
    assert!(body["error"]
        .as_str()
        .unwrap()
        .contains("NAMIDB_HTTP_REQUEST_TIMEOUT"));
}

#[tokio::test]
async fn the_layer_codes_an_uncoded_503_as_retryable_with_a_header() {
    let response = (
        StatusCode::SERVICE_UNAVAILABLE,
        axum::Json(serde_json::json!({"error": "another flush is already running"})),
    )
        .into_response();
    let (_, headers, body) = normalized(response).await;
    assert_eq!(body["code"], "unavailable");
    assert_eq!(body["retryable"], true);
    assert_eq!(body["retry_after_ms"], 2000);
    assert_eq!(headers.get(header::RETRY_AFTER).unwrap(), "2");
}

#[tokio::test]
async fn the_layer_strips_retry_after_from_non_retryable_answers() {
    let mut response = (
        StatusCode::BAD_REQUEST,
        axum::Json(serde_json::json!({"error": "bad", "code": "parse_error"})),
    )
        .into_response();
    response
        .headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from(2));
    let (_, headers, body) = normalized(response).await;
    assert_eq!(body["retryable"], false);
    assert_eq!(body["neo4j_code"], "Neo.ClientError.Statement.SyntaxError");
    assert!(!headers.contains_key(header::RETRY_AFTER));

    // An explicit `retryable: false` (a statement list that already ran
    // statements) wins over the code's default.
    let mut response = (
        StatusCode::SERVICE_UNAVAILABLE,
        axum::Json(serde_json::json!({"error": "x", "code": "overloaded", "retryable": false})),
    )
        .into_response();
    response
        .headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from(2));
    let (_, headers, body) = normalized(response).await;
    assert_eq!(body["retryable"], false);
    assert!(body.get("retry_after_ms").is_none());
    assert!(!headers.contains_key(header::RETRY_AFTER));
}

#[tokio::test]
async fn the_layer_keeps_a_site_retry_after_and_mirrors_it_in_the_body() {
    let mut response = (
        StatusCode::SERVICE_UNAVAILABLE,
        axum::Json(serde_json::json!({"error": "x", "code": "write_stall_l0"})),
    )
        .into_response();
    response
        .headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from(7));
    let (_, headers, body) = normalized(response).await;
    assert_eq!(body["retry_after_ms"], 7000);
    assert_eq!(headers.get(header::RETRY_AFTER).unwrap(), "7");
}

#[tokio::test]
async fn a_refusal_response_passes_the_layer_unchanged() {
    let response = Refusal::new("writer_busy", "busy")
        .field("applied", false)
        .retry_after(Duration::from_millis(1500))
        .into_response();
    let (status, headers, body) = normalized(response).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["applied"], false);
    assert_eq!(body["retry_after_ms"], 1500);
    // Whole seconds, rounded up.
    assert_eq!(headers.get(header::RETRY_AFTER).unwrap(), "2");
}

/// rW67-1: an error body larger than the layer buffers passes through byte
/// for byte, and the layer never adds `Retry-After` to it: the unread body
/// (here a statement list that ran a write) may say retrying is unsafe.
#[tokio::test]
async fn the_layer_passes_a_large_error_body_through_without_adding_retry_after() {
    let results: Vec<serde_json::Value> = (0..2_000)
        .map(
            |i| serde_json::json!({"columns": ["pad"], "rows": [{"pad": "x".repeat(200), "i": i}]}),
        )
        .collect();
    let object = serde_json::json!({
        "error": "the HTTP request time limit is nearly spent",
        "failed_statement": 1,
        "retryable": false,
        "results": results,
    });
    let raw = serde_json::to_vec(&object).unwrap();
    assert!(raw.len() > NORMALIZE_MAX_BODY, "{}", raw.len());
    // In several chunks, as a streamed body arrives.
    let chunks: Vec<Result<axum::body::Bytes, std::io::Error>> = raw
        .chunks(64 * 1024)
        .map(|c| Ok(axum::body::Bytes::copy_from_slice(c)))
        .collect();
    let mut response = Response::new(axum::body::Body::from_stream(futures::stream::iter(chunks)));
    *response.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let out = normalize_response(response).await;
    assert_eq!(out.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        !out.headers().contains_key(header::RETRY_AFTER),
        "{:?}",
        out.headers()
    );
    let bytes = to_bytes(out.into_body(), usize::MAX).await.unwrap();
    assert_eq!(bytes.len(), raw.len(), "the body is intact");
    assert_eq!(&bytes[..], &raw[..]);

    // A large body that is not JSON passes through as well, without a header.
    let text = "e".repeat(NORMALIZE_MAX_BODY + 1);
    let response = (StatusCode::TOO_MANY_REQUESTS, text.clone()).into_response();
    let out = normalize_response(response).await;
    assert!(!out.headers().contains_key(header::RETRY_AFTER));
    let bytes = to_bytes(out.into_body(), usize::MAX).await.unwrap();
    assert_eq!(bytes.len(), text.len());

    // A small body that is not JSON: no header is invented either, and a
    // producer's own header on a retryable status stays.
    let response = (StatusCode::SERVICE_UNAVAILABLE, "busy").into_response();
    let out = normalize_response(response).await;
    assert!(!out.headers().contains_key(header::RETRY_AFTER));
    let mut response = (StatusCode::SERVICE_UNAVAILABLE, "busy").into_response();
    response
        .headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from(3));
    let out = normalize_response(response).await;
    assert_eq!(out.headers().get(header::RETRY_AFTER).unwrap(), "3");
    let mut response = (StatusCode::BAD_REQUEST, "bad").into_response();
    response
        .headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from(3));
    let out = normalize_response(response).await;
    assert!(!out.headers().contains_key(header::RETRY_AFTER));
}

/// rW67-1: a statement-list error object completed at its source is left
/// alone by the layer, results and all.
#[tokio::test]
async fn a_decided_answer_passes_the_layer_unchanged() {
    let mut object = serde_json::Map::new();
    object.insert("error".into(), "stopped".into());
    object.insert("retryable".into(), false.into());
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(header::RETRY_AFTER, HeaderValue::from(2));
    normalize_decided(&mut object, &mut headers, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(object["code"], "unavailable");
    assert_eq!(object["retryable"], false);
    assert!(object.get("neo4j_code").is_some());
    assert!(!headers.contains_key(header::RETRY_AFTER));
    let mut response = (
        StatusCode::SERVICE_UNAVAILABLE,
        axum::Json(serde_json::Value::Object(object.clone())),
    )
        .into_response();
    mark_normalized(&mut response);
    let (_, headers, body) = normalized(response).await;
    assert!(!headers.contains_key(header::RETRY_AFTER));
    assert_eq!(body, serde_json::Value::Object(object));
}

/// `docs/error-contract.md` lists every code of the table with its status,
/// retryability and Bolt class.
#[test]
fn the_documented_table_matches_the_contract() {
    let doc = include_str!("../../../docs/error-contract.md");
    for row in CONTRACT {
        let line = doc
            .lines()
            .find(|line| line.starts_with(&format!("| `{}` |", row.code)))
            .unwrap_or_else(|| panic!("{} is not documented", row.code));
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        assert_eq!(cells[2], row.http_status.to_string(), "{line}");
        assert_eq!(cells[3], if row.retryable { "yes" } else { "no" }, "{line}");
        assert_eq!(cells[4], format!("`{}`", row.neo4j_code), "{line}");
        assert_eq!(cells[5], row.gql_status, "{line}");
        assert_eq!(cells[7], row.meaning, "{line}");
    }
}

/// The Bolt mapping of executor errors goes through the contract, except
/// constraint and runtime errors, which keep their 3.7 classes and text.
#[test]
fn bolt_failures_follow_the_contract() {
    let workspace = crate::bolt::map_exec_err_ref(&ExecError::Storage(E::QueryWorkspaceExceeded {
        operation: "exact",
        required_bytes: 2,
        capacity_bytes: 1,
    }));
    assert_eq!(workspace.code(), RESOURCE_LIMIT);
    assert!(workspace
        .message()
        .starts_with("[search_workspace_capacity] storage: "));
    assert!(!workspace.message().contains("retry after"));

    let degraded = crate::bolt::map_exec_err_ref(&ExecError::Storage(E::Corrupted {
        path: "p".into(),
        detail: "d".into(),
    }));
    assert_eq!(degraded.code(), UNKNOWN, "corruption is not transient");

    let timeout = crate::bolt::map_exec_err_ref(&ExecError::Timeout);
    assert_eq!(timeout.code(), TIMED_OUT);
    assert_eq!(
        timeout.message(),
        "[timeout] query exceeded the configured timeout"
    );

    let constraint = crate::bolt::map_exec_err_ref(&ExecError::Constraint("dup".into()));
    assert_eq!(
        constraint.code(),
        "Neo.ClientError.Schema.ConstraintValidationFailed"
    );
    assert_eq!(constraint.message(), "dup");

    let runtime = crate::bolt::map_exec_err_ref(&ExecError::Runtime("bad".into()));
    assert_eq!(runtime.code(), "Neo.ClientError.Statement.ArgumentError");

    let busy = crate::writer_busy_refusal().into_bolt();
    assert_eq!(busy.code(), TRANSIENT);
    assert!(busy.message().starts_with("[writer_busy] "));
    assert!(
        busy.message().ends_with("; retry after 2000 ms"),
        "{}",
        busy.message()
    );
}

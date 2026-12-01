//! 3.6 gate r4 (T03.B): the HTTP body of a successful read, built on the
//! thread that ran the query and streamed row by row.
//!
//! Until 3.6.0-rc4 the read path handed the result rows back to the runtime
//! worker, built a `serde_json` tree of the whole result there (one map per
//! row), serialised the tree, and dropped rows and tree on that worker. With
//! mimalloc (3.6) that costs more than it did on glibc: the worker's heap
//! had no free pages of its own, so every map of the tree came from a fresh
//! page, and every row, allocated on the blocking-pool thread that ran the
//! query, was freed across threads. A 699,050-row `UNWIND ... RETURN x`
//! spent most of its time there.
//!
//! [`ReadOutput::build`] now runs on the query's own thread: it serialises
//! the body straight from the rows, one row's map at a time (built,
//! written, dropped, so the next row reuses its memory), and drops the rows
//! where they were allocated. The bytes are exactly what
//! `Json(CypherResponse { columns, rows: row_values(rows), write_outcome:
//! None })` wrote: same struct field names and order, the same
//! per-value conversion ([`crate::runtime_to_json`]), the same map order.
//! The working-memory charge is unchanged (the full tree is still charged,
//! so nothing that was refused before is admitted now). The peak is lower:
//! at most one row's tree exists at a time.
//!
//! `NAMIDB_HTTP_READ_BODY=legacy` restores the rc4 path.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

use axum::body::Bytes;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::ser::{Error as _, SerializeMap, SerializeSeq};
use serde::{Serialize, Serializer};

/// Env switch; `legacy` / `0` / `off` / `false` builds the body as rc4 did.
pub(crate) const READ_BODY_ENV: &str = "NAMIDB_HTTP_READ_BODY";

/// Rows between two looks at the request's cancel flag while serialising.
const CANCEL_STRIDE: usize = 4096;

/// The serialiser error a raised cancel flag stops the body with.
const CANCELLED: &str = "read cancelled";

fn parse(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|raw| raw.trim().to_ascii_lowercase()).as_deref(),
        Some("legacy" | "0" | "off" | "false")
    )
}

/// Test override of [`on_query_thread`]: 0 none, 1 on, 2 off.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Force [`on_query_thread`] process-wide (`None` restores the
/// environment), for differential tests.
#[doc(hidden)]
pub fn set_read_body_on_query_thread_for_tests(on: Option<bool>) {
    OVERRIDE.store(
        match on {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Whether read bodies are built on the query's thread (default on).
pub(crate) fn on_query_thread() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var(READ_BODY_ENV).ok().as_deref()))
}

/// What the isolated read hands back to the handler.
pub(crate) enum ReadOutput {
    /// The rows, for the handler to render (`NAMIDB_HTTP_READ_BODY=legacy`).
    Rows(Vec<namidb_query::Row>),
    /// The serialised body, or the serialiser's error text.
    Body(Result<Bytes, String>),
}

/// Why [`serialize_read_body`] stopped.
#[derive(Debug)]
enum BodyError {
    /// The request's cancel flag was raised (client gone, admin cancel).
    Cancelled,
    /// The serialiser failed (it has no failing input today).
    Serialize(String),
}

impl ReadOutput {
    /// Render `rows` as the handler would (see the module docs), or hand
    /// them back unchanged when the switch is off. Consumes and drops the
    /// rows on the calling thread. A cancel raised while the body is written
    /// (client gone, admin cancel) answers as a cancelled query.
    pub(crate) fn build(
        plan: &namidb_query::LogicalPlan,
        rows: Vec<namidb_query::Row>,
        on_query_thread: bool,
    ) -> Result<Self, namidb_query::exec::ExecError> {
        if !on_query_thread {
            return Ok(ReadOutput::Rows(rows));
        }
        let columns = namidb_query::result_columns(plan, &rows);
        let cancel = namidb_storage::cancel::current_cancel_flag();
        let body = serialize_read_body(&columns, &rows, cancel);
        drop(rows);
        match body {
            Ok(bytes) => Ok(ReadOutput::Body(Ok(bytes))),
            Err(BodyError::Cancelled) => Err(namidb_query::exec::ExecError::Cancelled),
            Err(BodyError::Serialize(error)) => Ok(ReadOutput::Body(Err(error))),
        }
    }

    /// The response for this output.
    pub(crate) fn into_response(self, plan: &namidb_query::LogicalPlan) -> Response {
        match self {
            ReadOutput::Rows(rows) => {
                let (columns, rows) = crate::rows_to_json(plan, &rows);
                axum::Json(crate::CypherResponse {
                    columns,
                    rows,
                    write_outcome: None,
                })
                .into_response()
            }
            // As `axum::Json` answers.
            ReadOutput::Body(Ok(bytes)) => (
                [(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                )],
                bytes,
            )
                .into_response(),
            ReadOutput::Body(Err(error)) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                [(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("text/plain; charset=utf-8"),
                )],
                error,
            )
                .into_response(),
        }
    }
}

/// `{"columns":[..],"rows":[..]}` exactly as `CypherResponse` serialises
/// with `write_outcome: None`.
#[derive(Serialize)]
struct ReadBody<'a> {
    columns: &'a [String],
    rows: RowsJson<'a>,
}

struct RowsJson<'a> {
    rows: &'a [namidb_query::Row],
    cancel: Option<Arc<AtomicBool>>,
}

/// One row as the map `row_values` built for it, written entry by entry.
struct RowJson<'a>(&'a namidb_query::Row);

impl Serialize for RowJson<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let bindings = &self.0.bindings;
        let mut map = serializer.serialize_map(Some(bindings.len()))?;
        for (key, value) in bindings {
            map.serialize_entry(key, &crate::runtime_to_json(value))?;
        }
        map.end()
    }
}

impl Serialize for RowsJson<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.rows.len()))?;
        for (i, row) in self.rows.iter().enumerate() {
            // A client that went away stops the body too (the query itself
            // has already finished).
            if i % CANCEL_STRIDE == 0
                && self
                    .cancel
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                return Err(S::Error::custom(CANCELLED));
            }
            seq.serialize_element(&RowJson(row))?;
        }
        seq.end()
    }
}

fn serialize_read_body(
    columns: &[String],
    rows: &[namidb_query::Row],
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Bytes, BodyError> {
    let cancelled = || {
        cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    };
    let mut out = Vec::new();
    let written = serde_json::to_writer(
        &mut out,
        &ReadBody {
            columns,
            rows: RowsJson {
                rows,
                cancel: cancel.clone(),
            },
        },
    );
    match written {
        Ok(()) => Ok(Bytes::from(out)),
        Err(_) if cancelled() => Err(BodyError::Cancelled),
        Err(error) => Err(BodyError::Serialize(error.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use namidb_query::{Row, RuntimeValue};
    use std::collections::BTreeMap;

    fn legacy_bytes(columns: &[String], rows: &[Row]) -> Vec<u8> {
        serde_json::to_vec(&crate::CypherResponse {
            columns: columns.to_vec(),
            rows: crate::row_values(rows),
            write_outcome: None,
        })
        .unwrap()
    }

    #[test]
    fn env_values() {
        assert!(parse(None));
        assert!(parse(Some("on")));
        assert!(!parse(Some("legacy")));
        assert!(!parse(Some(" OFF ")));
        assert!(!parse(Some("0")));
    }

    /// The streamed body is byte for byte the rc4 body, for every value
    /// kind a row can carry.
    #[test]
    fn streamed_body_equals_the_tree_body() {
        let mut props = BTreeMap::new();
        props.insert("name".to_string(), RuntimeValue::String("a\"b\n".into()));
        props.insert("n".to_string(), RuntimeValue::Integer(-7));
        let rows = vec![
            Row::new()
                .with("x", RuntimeValue::Integer(1))
                .with("f", RuntimeValue::Float(0.1))
                .with("nan", RuntimeValue::Float(f64::NAN))
                .with("s", RuntimeValue::String("é😀".into()))
                .with("b", RuntimeValue::Bool(true))
                .with("z", RuntimeValue::Null)
                .with("by", RuntimeValue::Bytes(vec![0, 1, 255]))
                .with("v", RuntimeValue::Vector(vec![0.5, -1.25]))
                .with(
                    "l",
                    RuntimeValue::List(vec![
                        RuntimeValue::Integer(2),
                        RuntimeValue::Map(props.clone()),
                    ]),
                )
                .with("m", RuntimeValue::Map(props)),
            Row::new(),
            Row::new().with("x", RuntimeValue::Integer(i64::MIN)),
        ];
        let columns = vec!["x".to_string(), "f".to_string()];
        let streamed = serialize_read_body(&columns, &rows, None).unwrap();
        assert_eq!(&streamed[..], &legacy_bytes(&columns, &rows)[..]);
        // Empty result.
        let streamed = serialize_read_body(&columns, &[], None).unwrap();
        assert_eq!(&streamed[..], &legacy_bytes(&columns, &[])[..]);
    }

    #[test]
    fn a_raised_cancel_flag_stops_the_body() {
        let rows = vec![Row::new().with("x", RuntimeValue::Integer(1))];
        let flag = Arc::new(AtomicBool::new(true));
        assert!(matches!(
            serialize_read_body(&[], &rows, Some(flag)),
            Err(BodyError::Cancelled)
        ));
    }
}

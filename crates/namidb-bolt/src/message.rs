//! Bolt request and response messages.
//!
//! On the wire every message is a PackStream `Struct` with a 1-byte
//! tag plus N positional fields. This module decodes inbound bytes
//! into [`Request`] and encodes [`Response`] back out, leaning on the
//! generic codec in [`crate::codec`].
//!
//! See RFC-022 §"Message vocabulary" for the v5.4 surface.

use std::collections::BTreeMap;

use bytes::BytesMut;

use crate::codec::{decode_with_limit, encode};
use crate::error::{BoltError, Result};
use crate::value::{struct_tag, Value};

/// Pre-auth message body cap. After LOGON the session may raise it.
pub const PRE_AUTH_MESSAGE_BYTES: usize = 64 * 1024;
/// Default post-auth message body cap.
///
/// Vector ingest sends every Bolt float as a PackStream `Float` (nine bytes),
/// so a legitimate 2,000-row batch of 1,024-dimensional embeddings is already
/// about 18 MiB before map/key overhead. 64 MiB leaves useful batch headroom
/// while preserving a finite per-connection allocation bound.
pub const DEFAULT_POST_AUTH_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

/// Backward-compatible name for the default post-auth message cap.
///
/// A server session may override this value after authentication; callers
/// that need the production default can continue using the original constant.
pub const POST_AUTH_MESSAGE_BYTES: usize = DEFAULT_POST_AUTH_MESSAGE_BYTES;

/// A NamiDB bookmark: the manifest version a client has seen, optionally
/// scoped to the database (namespace) it came from.
///
/// Wire forms: `namidb:<namespace>:v<N>` (emitted since 3.6, so a bookmark
/// from one database never makes another wait) and `namidb:v<N>` (emitted
/// before 3.6, still accepted, applies to whatever database the request
/// targets). Bookmarks are opaque to clients; anything else (a malformed or
/// foreign bookmark) is ignored, never an error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bookmark {
    pub namespace: Option<String>,
    pub version: u64,
}

impl Bookmark {
    /// Parse one bookmark string; `None` for anything that is not a
    /// NamiDB bookmark.
    pub fn parse(raw: &str) -> Option<Self> {
        let rest = raw.strip_prefix("namidb:")?;
        let (namespace, version) = match rest.rsplit_once(':') {
            Some((namespace, version)) => {
                let valid = !namespace.is_empty()
                    && namespace
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_');
                if !valid {
                    return None;
                }
                (Some(namespace.to_string()), version)
            }
            None => (None, rest),
        };
        let digits = version.strip_prefix('v')?;
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some(Self {
            namespace,
            version: digits.parse().ok()?,
        })
    }

    /// The wire form: namespaced when `namespace` is set.
    pub fn format(namespace: Option<&str>, version: u64) -> String {
        match namespace {
            Some(namespace) => format!("namidb:{namespace}:v{version}"),
            None => format!("namidb:v{version}"),
        }
    }

    /// Whether this bookmark constrains a request on `namespace` (an
    /// un-namespaced bookmark constrains every database).
    pub fn applies_to(&self, namespace: &str) -> bool {
        self.namespace.as_deref().is_none_or(|ns| ns == namespace)
    }

    /// The highest version among `bookmarks` that applies to `namespace`.
    pub fn min_version_for(bookmarks: &[Bookmark], namespace: &str) -> Option<u64> {
        bookmarks
            .iter()
            .filter(|b| b.applies_to(namespace))
            .map(|b| b.version)
            .max()
    }
}

/// The NamiDB bookmarks in a BEGIN / RUN `extra` map's `bookmarks` list, in
/// order. A missing key, a non-list value or entries that are not NamiDB
/// bookmarks yield nothing. At most [`MAX_BOOKMARKS`] entries are read.
pub fn bookmarks_from_extra(extra: &BTreeMap<String, Value>) -> Vec<Bookmark> {
    match extra.get("bookmarks") {
        Some(Value::List(items)) => items
            .iter()
            .take(MAX_BOOKMARKS)
            .filter_map(|item| match item {
                Value::String(raw) => Bookmark::parse(raw),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Bookmarks read from one request; drivers send one per database a session
/// touched, so this is far above any real list.
pub const MAX_BOOKMARKS: usize = 256;

/// Request messages a client can send.
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Hello(BTreeMap<String, Value>),
    Logon(BTreeMap<String, Value>),
    Logoff,
    Goodbye,
    Reset,
    Run {
        cypher: String,
        params: BTreeMap<String, Value>,
        extra: BTreeMap<String, Value>,
    },
    Pull {
        extra: BTreeMap<String, Value>,
    },
    Discard {
        extra: BTreeMap<String, Value>,
    },
    Begin(BTreeMap<String, Value>),
    Commit,
    Rollback,
    Route {
        routing: BTreeMap<String, Value>,
        bookmarks: Vec<Value>,
        extra: Value, // db / impersonated_user — driver-shaped, opaque to us
    },
    Telemetry(BTreeMap<String, Value>),
    /// Marker for an unrecognised struct tag. The session emits a
    /// `FAILURE { code: "Neo.ClientError.Request.Invalid" }` and
    /// transitions to `FAILED` (until RESET).
    Unknown {
        tag: u8,
        fields: Vec<Value>,
    },
}

impl Request {
    /// Decode a Bolt request message from a body that came off the
    /// chunked framing layer. The body must be a single PackStream
    /// `Struct` value.
    pub fn decode(body: &[u8], max_len: usize) -> Result<Self> {
        let mut slice: &[u8] = body;
        let value = decode_with_limit(&mut slice, max_len)?;
        if !slice.is_empty() {
            return Err(BoltError::Protocol(format!(
                "trailing bytes after message struct: {} bytes",
                slice.len()
            )));
        }
        Self::from_value(value)
    }

    fn from_value(value: Value) -> Result<Self> {
        let (tag, mut fields) = match value {
            Value::Struct { tag, fields } => (tag, fields),
            other => {
                return Err(BoltError::Protocol(format!(
                    "expected Struct message, got {}",
                    other.type_name()
                )));
            }
        };
        match tag {
            struct_tag::HELLO => {
                let extra = take_map_field("HELLO", &mut fields, 0)?;
                Ok(Request::Hello(extra))
            }
            struct_tag::LOGON => {
                let extra = take_map_field("LOGON", &mut fields, 0)?;
                Ok(Request::Logon(extra))
            }
            struct_tag::LOGOFF => Ok(Request::Logoff),
            struct_tag::GOODBYE => Ok(Request::Goodbye),
            struct_tag::RESET => Ok(Request::Reset),
            struct_tag::RUN => {
                let cypher = take_string_field("RUN", &mut fields, 0)?;
                let params = take_map_field("RUN", &mut fields, 1)?;
                let extra = take_optional_field(&mut fields, 2)
                    .map(|v| match v {
                        Value::Map(m) => Ok(m),
                        other => Err(BoltError::MalformedStruct {
                            struct_name: "RUN",
                            detail: format!("field 2 must be Map, got {}", other.type_name()),
                        }),
                    })
                    .transpose()?
                    .unwrap_or_default();
                Ok(Request::Run {
                    cypher,
                    params,
                    extra,
                })
            }
            struct_tag::PULL => {
                let extra = take_map_field("PULL", &mut fields, 0)?;
                Ok(Request::Pull { extra })
            }
            struct_tag::DISCARD => {
                let extra = take_map_field("DISCARD", &mut fields, 0)?;
                Ok(Request::Discard { extra })
            }
            struct_tag::BEGIN => {
                let extra = take_map_field("BEGIN", &mut fields, 0)?;
                Ok(Request::Begin(extra))
            }
            struct_tag::COMMIT => Ok(Request::Commit),
            struct_tag::ROLLBACK => Ok(Request::Rollback),
            struct_tag::ROUTE => {
                let routing = take_map_field("ROUTE", &mut fields, 0)?;
                let bookmarks = match take_optional_field(&mut fields, 1) {
                    Some(Value::List(items)) => items,
                    Some(Value::Null) | None => Vec::new(),
                    Some(other) => {
                        return Err(BoltError::MalformedStruct {
                            struct_name: "ROUTE",
                            detail: format!("field 1 must be List, got {}", other.type_name()),
                        });
                    }
                };
                let extra = take_optional_field(&mut fields, 2).unwrap_or(Value::Null);
                Ok(Request::Route {
                    routing,
                    bookmarks,
                    extra,
                })
            }
            struct_tag::TELEMETRY => {
                let extra = take_map_field("TELEMETRY", &mut fields, 0)?;
                Ok(Request::Telemetry(extra))
            }
            other => Ok(Request::Unknown { tag: other, fields }),
        }
    }

    /// The static label this message carries on the wire. Used by the
    /// session to log + by error reporting to name the offender.
    pub fn name(&self) -> &'static str {
        match self {
            Request::Hello(_) => "HELLO",
            Request::Logon(_) => "LOGON",
            Request::Logoff => "LOGOFF",
            Request::Goodbye => "GOODBYE",
            Request::Reset => "RESET",
            Request::Run { .. } => "RUN",
            Request::Pull { .. } => "PULL",
            Request::Discard { .. } => "DISCARD",
            Request::Begin(_) => "BEGIN",
            Request::Commit => "COMMIT",
            Request::Rollback => "ROLLBACK",
            Request::Route { .. } => "ROUTE",
            Request::Telemetry(_) => "TELEMETRY",
            Request::Unknown { .. } => "UNKNOWN",
        }
    }
}

fn take_map_field(
    struct_name: &'static str,
    fields: &mut [Value],
    idx: usize,
) -> Result<BTreeMap<String, Value>> {
    match take_optional_field(fields, idx) {
        Some(Value::Map(m)) => Ok(m),
        Some(other) => Err(BoltError::MalformedStruct {
            struct_name,
            detail: format!("field {idx} must be Map, got {}", other.type_name()),
        }),
        None => Err(BoltError::MalformedStruct {
            struct_name,
            detail: format!("missing field at index {idx}"),
        }),
    }
}

fn take_string_field(
    struct_name: &'static str,
    fields: &mut [Value],
    idx: usize,
) -> Result<String> {
    match take_optional_field(fields, idx) {
        Some(Value::String(s)) => Ok(s),
        Some(other) => Err(BoltError::MalformedStruct {
            struct_name,
            detail: format!("field {idx} must be String, got {}", other.type_name()),
        }),
        None => Err(BoltError::MalformedStruct {
            struct_name,
            detail: format!("missing field at index {idx}"),
        }),
    }
}

fn take_optional_field(fields: &mut [Value], idx: usize) -> Option<Value> {
    fields
        .get_mut(idx)
        .map(|value| std::mem::replace(value, Value::Null))
}

/// Response messages a server sends.
#[derive(Debug, Clone, PartialEq)]
pub enum Response {
    Success(BTreeMap<String, Value>),
    Record(Vec<Value>),
    Ignored,
    Failure(BTreeMap<String, Value>),
}

impl Response {
    pub fn name(&self) -> &'static str {
        match self {
            Response::Success(_) => "SUCCESS",
            Response::Record(_) => "RECORD",
            Response::Ignored => "IGNORED",
            Response::Failure(_) => "FAILURE",
        }
    }

    /// Encode the response as a single PackStream-encoded message
    /// body (no chunked framing, that lives in [`crate::chunk`]).
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut buf = BytesMut::new();
        let value = self.to_value();
        encode(&mut buf, &value)?;
        Ok(buf.to_vec())
    }

    fn to_value(&self) -> Value {
        match self {
            Response::Success(meta) => Value::Struct {
                tag: struct_tag::SUCCESS,
                fields: vec![Value::Map(meta.clone())],
            },
            Response::Record(values) => Value::Struct {
                tag: struct_tag::RECORD,
                fields: vec![Value::List(values.clone())],
            },
            Response::Ignored => Value::Struct {
                tag: struct_tag::IGNORED,
                fields: vec![],
            },
            Response::Failure(meta) => Value::Struct {
                tag: struct_tag::FAILURE,
                fields: vec![Value::Map(meta.clone())],
            },
        }
    }

    /// Convenience: build a `FAILURE { code, message }` map.
    pub fn failure(code: &str, message: impl Into<String>) -> Self {
        let mut m = BTreeMap::new();
        m.insert("code".into(), Value::String(code.into()));
        m.insert("message".into(), Value::String(message.into()));
        Response::Failure(m)
    }

    /// Bolt >= 5.7: `FAILURE` additionally carries the GQL error fields —
    /// `gql_status` (per-family, from [`gql_status_for_code`]),
    /// `description`, and a `diagnostic_record` with the spec's default
    /// keys. GQL-aware drivers (5.23+) surface these instead of the 50N42
    /// polyfill they apply to older protocol versions.
    pub fn failure_with_gql(code: &str, message: impl Into<String>) -> Self {
        let message = message.into();
        let mut m = BTreeMap::new();
        // 5.7 renamed the FAILURE code key to `neo4j_code` — official
        // drivers on a >= 5.7 session read ONLY that key and fall back to
        // UnknownError when it is absent (observed with the Python driver).
        // Keep `code` too: harmless, and raw-protocol consumers that
        // negotiated 5.7 but read the old key keep working.
        m.insert("neo4j_code".into(), Value::String(code.into()));
        m.insert("code".into(), Value::String(code.into()));
        m.insert("message".into(), Value::String(message.clone()));
        m.insert(
            "gql_status".into(),
            Value::String(gql_status_for_code(code).into()),
        );
        m.insert(
            "description".into(),
            Value::String(format!("error: {message}")),
        );
        let mut diag = BTreeMap::new();
        diag.insert("OPERATION".into(), Value::String(String::new()));
        diag.insert("OPERATION_CODE".into(), Value::String("0".into()));
        diag.insert("CURRENT_SCHEMA".into(), Value::String("/".into()));
        m.insert("diagnostic_record".into(), Value::Map(diag));
        Response::Failure(m)
    }

    /// Convenience: build an empty `SUCCESS {}`.
    pub fn success_empty() -> Self {
        Response::Success(BTreeMap::new())
    }
}

/// GQLSTATUS for a dotted Neo4j-shaped failure code (Bolt >= 5.7).
/// Class-accurate GQL/SQLSTATE families, mirroring the HTTP body taxonomy:
/// 42001 syntax, 42000 semantic, 0A000 not supported, 22000 evaluation,
/// 23000 constraint, 57014 timeout, 54000 deterministic result limits,
/// 53000 transient resource pressure, 28000 unauthenticated, 42501
/// insufficient privilege, 08000 protocol misuse — and 50N42 for anything
/// unclassified, the same value GQL-aware drivers polyfill on older
/// protocol versions.
pub fn gql_status_for_code(code: &str) -> &'static str {
    match code {
        "Neo.ClientError.Statement.SyntaxError" => "42001",
        "Neo.ClientError.Statement.SemanticError" => "42000",
        "Neo.ClientError.Statement.NotSupported" => "0A000",
        "Neo.ClientError.Statement.ArgumentError" => "22000",
        "Neo.ClientError.Schema.ConstraintValidationFailed" => "23000",
        "Neo.ClientError.Transaction.TransactionTimedOut" => "57014",
        "Neo.ClientError.Statement.ResourceLimitExceeded" => "54000",
        "Neo.TransientError.General.DatabaseUnavailable"
        | "Neo.TransientError.Transaction.LockClientStopped" => "53000",
        "Neo.ClientError.Security.Unauthorized" => "28000",
        "Neo.ClientError.Security.Forbidden" => "42501",
        "Neo.ClientError.Request.Invalid" => "08000",
        _ => "50N42",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::encode;

    fn pack_struct(tag: u8, fields: Vec<Value>) -> Vec<u8> {
        let mut buf = BytesMut::new();
        encode(&mut buf, &Value::Struct { tag, fields }).unwrap();
        buf.to_vec()
    }

    #[test]
    fn decode_hello_minimal() {
        let mut m = BTreeMap::new();
        m.insert(
            "user_agent".into(),
            Value::String("neo4j-python/5.27.0".into()),
        );
        let body = pack_struct(struct_tag::HELLO, vec![Value::Map(m.clone())]);
        let req = Request::decode(&body, POST_AUTH_MESSAGE_BYTES).unwrap();
        assert_eq!(req, Request::Hello(m));
    }

    #[test]
    fn decode_run_with_extras() {
        let mut params = BTreeMap::new();
        params.insert("name".into(), Value::String("Alice".into()));
        let mut extra = BTreeMap::new();
        extra.insert("mode".into(), Value::String("r".into()));
        let body = pack_struct(
            struct_tag::RUN,
            vec![
                Value::String("MATCH (n) RETURN n LIMIT $k".into()),
                Value::Map(params.clone()),
                Value::Map(extra.clone()),
            ],
        );
        let req = Request::decode(&body, POST_AUTH_MESSAGE_BYTES).unwrap();
        match req {
            Request::Run {
                cypher,
                params: p,
                extra: e,
            } => {
                assert_eq!(cypher, "MATCH (n) RETURN n LIMIT $k");
                assert_eq!(p, params);
                assert_eq!(e, extra);
            }
            other => panic!("expected Run, got {:?}", other),
        }
    }

    #[test]
    fn decode_zero_arg_messages() {
        for (tag, expected) in &[
            (struct_tag::GOODBYE, Request::Goodbye),
            (struct_tag::RESET, Request::Reset),
            (struct_tag::COMMIT, Request::Commit),
            (struct_tag::ROLLBACK, Request::Rollback),
            (struct_tag::LOGOFF, Request::Logoff),
        ] {
            let body = pack_struct(*tag, vec![]);
            let req = Request::decode(&body, POST_AUTH_MESSAGE_BYTES).unwrap();
            assert_eq!(&req, expected);
        }
    }

    #[test]
    fn decode_unknown_tag() {
        let body = pack_struct(0x77, vec![]);
        let req = Request::decode(&body, POST_AUTH_MESSAGE_BYTES).unwrap();
        match req {
            Request::Unknown { tag, fields } => {
                assert_eq!(tag, 0x77);
                assert!(fields.is_empty());
            }
            other => panic!("expected Unknown, got {:?}", other),
        }
    }

    #[test]
    fn encode_record_roundtrip() {
        let resp = Response::Record(vec![Value::Int(1), Value::String("ok".into())]);
        let bytes = resp.encode().unwrap();
        let mut slice: &[u8] = &bytes;
        let decoded = crate::codec::decode(&mut slice).unwrap();
        match decoded {
            Value::Struct { tag, fields } => {
                assert_eq!(tag, struct_tag::RECORD);
                assert_eq!(fields.len(), 1);
                match &fields[0] {
                    Value::List(items) => assert_eq!(items.len(), 2),
                    other => panic!("expected List, got {:?}", other),
                }
            }
            other => panic!("expected Struct, got {:?}", other),
        }
    }

    #[test]
    fn encode_failure_carries_code_and_message() {
        let resp = Response::failure("Neo.ClientError.Statement.SyntaxError", "bad parse");
        let bytes = resp.encode().unwrap();
        let mut slice: &[u8] = &bytes;
        let decoded = crate::codec::decode(&mut slice).unwrap();
        let (tag, fields) = match decoded {
            Value::Struct { tag, fields } => (tag, fields),
            other => panic!("expected Struct, got {:?}", other),
        };
        assert_eq!(tag, struct_tag::FAILURE);
        let map = fields[0].as_map().unwrap();
        assert_eq!(
            map.get("code").unwrap(),
            &Value::String("Neo.ClientError.Statement.SyntaxError".into())
        );
        assert_eq!(
            map.get("message").unwrap(),
            &Value::String("bad parse".into())
        );
    }

    #[test]
    fn trailing_bytes_rejected() {
        let body = pack_struct(struct_tag::RESET, vec![]);
        let mut padded = body.clone();
        padded.push(0xFF);
        let err = Request::decode(&padded, POST_AUTH_MESSAGE_BYTES).unwrap_err();
        assert!(matches!(err, BoltError::Protocol(_)));
    }
}

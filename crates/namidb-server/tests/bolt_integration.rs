//! End-to-end smoke test for the Bolt listener.
//!
//! Binds `namidb-server` on an OS-assigned port, drives a Bolt
//! session through `namidb-bolt`'s wire primitives (handshake,
//! chunked framing, message codec), and verifies that a CREATE
//! followed by a MATCH round-trips through the protocol.
//!
//! The test exercises the full pipeline:
//!
//! 1. Handshake (`0x6060B017` magic + Bolt 5.4).
//! 2. HELLO + LOGON with a bearer token.
//! 3. RUN `CREATE (a:Person {name: 'Alice', age: 30}) RETURN a.name AS name`
//!    + PULL — verifies the writer commits and the RECORD is shaped right.
//! 4. RUN `MATCH (p:Person) RETURN p.name, p.age` + PULL — verifies
//!    the read path sees the just-written node.
//! 5. GOODBYE.

use std::collections::BTreeMap;
use std::time::Duration;

use bytes::{BufMut, BytesMut};
use namidb_bolt::chunk::{read_message, write_message};
use namidb_bolt::codec::{decode, encode};
use namidb_bolt::message::{DEFAULT_POST_AUTH_MESSAGE_BYTES, POST_AUTH_MESSAGE_BYTES};
use namidb_bolt::value::{struct_tag, Value};
use namidb_bolt::Response;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

fn pack(v: &Value) -> Vec<u8> {
    let mut buf = BytesMut::new();
    encode(&mut buf, v).expect("encode");
    buf.to_vec()
}

fn put_tiny_string(buf: &mut BytesMut, value: &str) {
    assert!(value.len() <= 15, "test helper only accepts tiny strings");
    buf.put_u8(0x80 | value.len() as u8);
    buf.extend_from_slice(value.as_bytes());
}

/// Encode the real transport shape of a vector-ingest RUN without first
/// allocating two million `Value` enums on the test-client side.
///
/// PackStream represents every f64 as marker 0xC1 + eight big-endian bytes, so
/// 2,000 × 1,024 dimensions intentionally exceeds the historical 16 MiB cap.
/// The query ignores the parameter: this integration test isolates framing,
/// decoding and Config→Session wiring from storage/write-path memory.
fn pack_vector_batch_run(row_count: usize, dimensions: usize) -> Vec<u8> {
    assert!(row_count <= u16::MAX as usize);
    assert!(dimensions <= u16::MAX as usize);
    let estimated = row_count
        .saturating_mul(dimensions)
        .saturating_mul(9)
        .saturating_add(64 * 1024);
    let mut buf = BytesMut::with_capacity(estimated);

    // RUN is a three-field tiny struct, tag 0x10.
    buf.put_u8(0xB3);
    buf.put_u8(struct_tag::RUN);
    put_tiny_string(&mut buf, "RETURN 1 AS ok");

    // params = {rows: [{key: ..., embedding: [f64; dimensions]}, ...]}
    buf.put_u8(0xA1);
    put_tiny_string(&mut buf, "rows");
    buf.put_u8(0xD5); // List16
    buf.put_u16(row_count as u16);
    for row in 0..row_count {
        buf.put_u8(0xA2); // tiny Map(2)
        put_tiny_string(&mut buf, "key");
        put_tiny_string(&mut buf, &format!("k{row}"));
        put_tiny_string(&mut buf, "embedding");
        buf.put_u8(0xD5); // List16
        buf.put_u16(dimensions as u16);
        for _ in 0..dimensions {
            buf.put_u8(0xC1);
            buf.put_f64(0.25);
        }
    }

    buf.put_u8(0xA0); // empty RUN extras map
    buf.to_vec()
}

async fn send_msg(stream: &mut TcpStream, body: &[u8]) {
    write_message(stream, body).await.expect("write_message");
}

async fn recv_msg(stream: &mut TcpStream) -> Response {
    let body = read_message(stream, POST_AUTH_MESSAGE_BYTES)
        .await
        .expect("read_message");
    decode_response(&body)
}

fn decode_response(body: &[u8]) -> Response {
    let mut slice: &[u8] = body;
    let v = decode(&mut slice).expect("decode");
    let (tag, mut fields) = match v {
        Value::Struct { tag, fields } => (tag, fields),
        other => panic!("expected struct, got {:?}", other),
    };
    match tag {
        struct_tag::SUCCESS => Response::Success(
            fields
                .pop()
                .and_then(|v| match v {
                    Value::Map(m) => Some(m),
                    _ => None,
                })
                .unwrap_or_default(),
        ),
        struct_tag::RECORD => Response::Record(
            fields
                .pop()
                .and_then(|v| match v {
                    Value::List(l) => Some(l),
                    _ => None,
                })
                .unwrap_or_default(),
        ),
        struct_tag::IGNORED => Response::Ignored,
        struct_tag::FAILURE => Response::Failure(
            fields
                .pop()
                .and_then(|v| match v {
                    Value::Map(m) => Some(m),
                    _ => None,
                })
                .unwrap_or_default(),
        ),
        other => panic!("unexpected response tag 0x{:02X}", other),
    }
}

/// A loopback address for a server this file boots.
///
/// The server binds addresses, not listeners. Reserving a port with
/// `bind(0)` and dropping the listener before the server binds it again
/// races every other test in this binary: a concurrent `bind(0)` can be
/// handed the same port in between, the server's Bolt bind then fails, and
/// the test speaks Bolt to some other test's HTTP listener. These ports come
/// from below the kernel's ephemeral range, which `bind(0)` never hands out,
/// and each is used once per process; one that is already taken on the
/// machine is skipped.
fn reserve_addr() -> std::net::SocketAddr {
    use std::sync::atomic::{AtomicU32, Ordering};
    const FIRST: u32 = 20_000;
    const SPAN: u32 = 12_000;
    static NEXT: AtomicU32 = AtomicU32::new(0);
    // The servers bind their ports themselves, after this check, so two
    // test processes could both find a port free and boot onto it: nextest
    // runs every test in its own process, and processes started one after
    // the other have consecutive ids, so their scans started one port apart
    // and overlapped at once. A test then reached another test's server (a
    // failure within milliseconds, a different test each run). A port is
    // now also claimed with an exclusive lock on a file named after it,
    // held until this process exits, so no other test process takes it.
    static HELD: std::sync::Mutex<Vec<std::fs::File>> = std::sync::Mutex::new(Vec::new());
    let dir = std::env::temp_dir().join("namidb-test-ports");
    let _ = std::fs::create_dir_all(&dir);
    let offset = std::process::id() % SPAN;
    for _ in 0..SPAN {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let port = (FIRST + (offset + n) % SPAN) as u16;
        let Ok(claim) = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join(port.to_string()))
        else {
            continue;
        };
        if claim.try_lock().is_err() {
            continue;
        }
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        if std::net::TcpListener::bind(addr).is_ok() {
            HELD.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(claim);
            return addr;
        }
    }
    panic!("no free loopback port in {FIRST}..{}", FIRST + SPAN);
}

async fn handshake(stream: &mut TcpStream) {
    // 0x6060B017 magic + Bolt 5.4 only.
    let bytes = [
        0x60, 0x60, 0xB0, 0x17, // magic
        0x00, 0x00, 0x04, 0x05, // 5.4
        0x00, 0x00, 0x00, 0x00, //
        0x00, 0x00, 0x00, 0x00, //
        0x00, 0x00, 0x00, 0x00, //
    ];
    stream.write_all(&bytes).await.expect("handshake send");
    let mut reply = [0u8; 4];
    stream.read_exact(&mut reply).await.expect("handshake read");
    assert_eq!(reply, [0, 0, 4, 5], "expected Bolt 5.4 negotiated");
}

/// Boot with RFC-034 group commit enabled (2 ms window) — exercises the
/// committer task `run()` spawns plus the Bolt grouped auto-commit path.
async fn boot_bolt_grouped(ns: &str) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let bolt_addr = reserve_addr();
    let http_addr = reserve_addr();
    let config = namidb_server::Config {
        store_uri: format!("memory://{ns}"),
        listen: http_addr,
        auth_token: Some("test-token".into()),
        auth_tokens_file: None,
        auth_tokens_reload_interval: std::time::Duration::ZERO,
        no_auth: false,
        backup_target_uri: None,
        group_commit_window: Duration::from_millis(2),
        #[cfg(feature = "jwt")]
        jwt: None,
        #[cfg(feature = "pdp")]
        pdp_url: None,
        flush_interval: Duration::ZERO,
        compaction_interval: Duration::ZERO,
        sweep_min_age: Duration::ZERO,
        sweep_superseded_min_age: Duration::ZERO,
        sweep_delete: false,
        restore_point_retention: Duration::ZERO,
        bolt_listen: Some(bolt_addr),
        bolt_max_message_bytes: DEFAULT_POST_AUTH_MESSAGE_BYTES,
        bolt_tx_timeout: Duration::ZERO,
        query_timeout: Duration::from_secs(30),
        write_timeout: Duration::from_secs(30),
        query_row_cap: 0,
        compaction_l0_trigger: 0,
        write_stall_l0: 0,
        write_stall_delay: Duration::ZERO,
        memtable_flush_bytes: 0,
        memtable_stall_bytes: 0,
        writer_lock_timeout: Duration::from_secs(5),
        tls_cert: None,
        tls_key: None,
        slow_query_threshold: Duration::ZERO,
        multi_tenant: false,
        default_namespace: ns.to_string(),
        max_namespaces: 100,
        namespace_idle_timeout: Duration::from_secs(3600),
        fence_policy: Default::default(),
        http_max_body_bytes: namidb_server::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
        http_request_timeout: None,
    };
    let task = tokio::spawn(async move {
        if let Err(e) = namidb_server::run(config).await {
            eprintln!("server exited: {e}");
        }
    });
    for _ in 0..50 {
        if TcpStream::connect(bolt_addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    (bolt_addr, task)
}

/// RFC-034 over Bolt: grouped auto-commit writes ACK durable and are
/// immediately readable on the same connection; a failing statement rolls
/// back alone and later writes keep working.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bolt_grouped_writes_ack_and_stay_readable() {
    let (bolt_addr, task) = boot_bolt_grouped("bolt-grouped").await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    for i in 0..5 {
        pull_all(&mut stream, &format!("CREATE (:G {{i: {i}}})")).await;
    }
    let (_, rows) = pull_all(&mut stream, "MATCH (g:G) RETURN count(g) AS c").await;
    assert_eq!(rows[0].get("c"), Some(&Value::Int(5)), "{rows:?}");

    // A failing statement (staged rows + eval error) rolls back alone.
    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String("CREATE (:G {i: 99}) WITH 1/0 AS x RETURN x".into()),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(&mut stream, &pack(&run)).await;
    assert!(
        matches!(recv_msg(&mut stream).await, Response::Failure(_)),
        "the failing statement must FAIL"
    );
    let reset = Value::Struct {
        tag: struct_tag::RESET,
        fields: vec![],
    };
    send_msg(&mut stream, &pack(&reset)).await;
    assert!(matches!(recv_msg(&mut stream).await, Response::Success(_)));
    let (_, rows) = pull_all(&mut stream, "MATCH (g:G) RETURN count(g) AS c").await;
    assert_eq!(
        rows[0].get("c"),
        Some(&Value::Int(5)),
        "the failed statement's row must not be durable: {rows:?}"
    );

    stream.shutdown().await.ok();
    task.abort();
}

/// Boot a MULTI-TENANT server with a Bolt listener and a tokens file.
async fn boot_bolt_multi(
    ns_prefix: &str,
    tokens_json: &str,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let tokens_path = std::env::temp_dir().join(format!("namidb-bolt-mt-tokens-{ns_prefix}.json"));
    std::fs::write(&tokens_path, tokens_json).unwrap();
    let bolt_addr = reserve_addr();
    let http_addr = reserve_addr();
    let config = namidb_server::Config {
        store_uri: format!("memory://{ns_prefix}"),
        listen: http_addr,
        auth_token: None,
        auth_tokens_file: Some(tokens_path),
        no_auth: false,
        backup_target_uri: None,
        // Grouped on purpose: the multi-tenant Bolt test then exercises the
        // registry-spawned per-namespace committers end to end.
        group_commit_window: Duration::from_millis(2),
        #[cfg(feature = "jwt")]
        jwt: None,
        #[cfg(feature = "pdp")]
        pdp_url: None,
        flush_interval: Duration::ZERO,
        compaction_interval: Duration::ZERO,
        sweep_min_age: Duration::ZERO,
        sweep_superseded_min_age: Duration::ZERO,
        sweep_delete: false,
        restore_point_retention: Duration::ZERO,
        bolt_listen: Some(bolt_addr),
        bolt_max_message_bytes: DEFAULT_POST_AUTH_MESSAGE_BYTES,
        bolt_tx_timeout: Duration::ZERO,
        query_timeout: Duration::from_secs(30),
        write_timeout: Duration::from_secs(30),
        query_row_cap: 0,
        compaction_l0_trigger: 0,
        write_stall_l0: 0,
        write_stall_delay: Duration::ZERO,
        memtable_flush_bytes: 0,
        memtable_stall_bytes: 0,
        writer_lock_timeout: Duration::from_secs(5),
        tls_cert: None,
        tls_key: None,
        slow_query_threshold: Duration::ZERO,
        multi_tenant: true,
        default_namespace: format!("{ns_prefix}-default"),
        max_namespaces: 100,
        namespace_idle_timeout: Duration::from_secs(3600),
        fence_policy: Default::default(),
        auth_tokens_reload_interval: std::time::Duration::ZERO,
        http_max_body_bytes: namidb_server::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
        http_request_timeout: None,
    };
    let task = tokio::spawn(async move {
        if let Err(e) = namidb_server::run(config).await {
            eprintln!("server exited: {e}");
        }
    });
    for _ in 0..50 {
        if TcpStream::connect(bolt_addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    (bolt_addr, task)
}

/// NDB-01 follow-up: Bolt in multi-tenant mode routes by the `db` field —
/// per-namespace isolation, token namespace scoping, and tx pinning.
#[tokio::test]
async fn bolt_multi_tenant_routes_by_db_field() {
    const TOKENS: &str = r#"{ "tokens": [
        { "name": "root", "token": "rootkey", "role": "read-write" },
        { "name": "acme", "token": "acmekey", "role": "read-write", "namespaces": ["acme"] }
    ] }"#;
    let (bolt_addr, task) = boot_bolt_multi("bolt-mt", TOKENS).await;

    // Unscoped token: write one node into each of two namespaces.
    let mut root = TcpStream::connect(bolt_addr).await.expect("connect");
    handshake(&mut root).await;
    hello_and_logon(&mut root, "rootkey").await;
    pull_all_on(&mut root, "CREATE (:T {ns: 'acme'})", Some("acme")).await;
    pull_all_on(&mut root, "CREATE (:T {ns: 'globex'})", Some("globex")).await;

    // Isolation: each namespace sees exactly its own node; the default
    // namespace (no db) sees none.
    let (_, rows) = pull_all_on(&mut root, "MATCH (t:T) RETURN t.ns AS ns", Some("acme")).await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].get("ns"), Some(&Value::String("acme".into())));
    let (_, rows) = pull_all_on(&mut root, "MATCH (t:T) RETURN t.ns AS ns", Some("globex")).await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].get("ns"), Some(&Value::String("globex".into())));
    let (_, rows) = pull_all(&mut root, "MATCH (t:T) RETURN t.ns AS ns").await;
    assert_eq!(rows.len(), 0, "default namespace must be empty: {rows:?}");

    // Explicit transaction pinned to its BEGIN db.
    let mut begin_extra = BTreeMap::new();
    begin_extra.insert("db".to_string(), Value::String("acme".into()));
    let begin = Value::Struct {
        tag: struct_tag::BEGIN,
        fields: vec![Value::Map(begin_extra)],
    };
    send_msg(&mut root, &pack(&begin)).await;
    assert!(
        matches!(recv_msg(&mut root).await, Response::Success(_)),
        "BEGIN with db must succeed"
    );
    pull_all(&mut root, "CREATE (:T {ns: 'acme-tx'})").await;
    let commit = Value::Struct {
        tag: struct_tag::COMMIT,
        fields: vec![],
    };
    send_msg(&mut root, &pack(&commit)).await;
    assert!(matches!(recv_msg(&mut root).await, Response::Success(_)));
    let (_, rows) = pull_all_on(&mut root, "MATCH (t:T) RETURN count(t) AS c", Some("acme")).await;
    assert_eq!(rows[0].get("c"), Some(&Value::Int(2)), "{rows:?}");
    root.shutdown().await.ok();

    // Scoped token: reaches its namespace, rejected elsewhere with the
    // security class (same rule as the HTTP middleware).
    let mut acme = TcpStream::connect(bolt_addr).await.expect("connect");
    handshake(&mut acme).await;
    hello_and_logon(&mut acme, "acmekey").await;
    let (_, rows) = pull_all_on(&mut acme, "MATCH (t:T) RETURN count(t) AS c", Some("acme")).await;
    assert_eq!(rows[0].get("c"), Some(&Value::Int(2)));
    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String("MATCH (t:T) RETURN t".into()),
            Value::Map(BTreeMap::new()),
            Value::Map({
                let mut m = BTreeMap::new();
                m.insert("db".to_string(), Value::String("globex".into()));
                m
            }),
        ],
    };
    send_msg(&mut acme, &pack(&run)).await;
    match recv_msg(&mut acme).await {
        Response::Failure(meta) => assert_eq!(
            meta.get("code"),
            Some(&Value::String("Neo.ClientError.Security.Forbidden".into())),
            "{meta:?}"
        ),
        other => panic!("scoped token must be rejected outside its scope, got {other:?}"),
    }
    acme.shutdown().await.ok();
    task.abort();
}

/// Handshake offering Bolt 5.7 (the GQLSTATUS boundary).
async fn handshake_v57(stream: &mut TcpStream) {
    let bytes = [
        0x60, 0x60, 0xB0, 0x17, // magic
        0x00, 0x00, 0x07, 0x05, // 5.7
        0x00, 0x00, 0x00, 0x00, //
        0x00, 0x00, 0x00, 0x00, //
        0x00, 0x00, 0x00, 0x00, //
    ];
    stream.write_all(&bytes).await.expect("handshake send");
    let mut reply = [0u8; 4];
    stream.read_exact(&mut reply).await.expect("handshake read");
    assert_eq!(reply, [0, 0, 7, 5], "expected Bolt 5.7 negotiated");
}

async fn hello_and_logon(stream: &mut TcpStream, token: &str) {
    // HELLO {} (v5 carries no auth here)
    let hello = Value::Struct {
        tag: struct_tag::HELLO,
        fields: vec![Value::Map({
            let mut m = BTreeMap::new();
            m.insert("user_agent".into(), Value::String("test-driver/0".into()));
            m
        })],
    };
    send_msg(stream, &pack(&hello)).await;
    let r = recv_msg(stream).await;
    assert!(
        matches!(r, Response::Success(_)),
        "HELLO not SUCCESS: {r:?}"
    );

    // LOGON {scheme: "basic", credentials: $token}
    let logon = Value::Struct {
        tag: struct_tag::LOGON,
        fields: vec![Value::Map({
            let mut m = BTreeMap::new();
            m.insert("scheme".into(), Value::String("basic".into()));
            m.insert("principal".into(), Value::String("ignored".into()));
            m.insert("credentials".into(), Value::String(token.into()));
            m
        })],
    };
    send_msg(stream, &pack(&logon)).await;
    let r = recv_msg(stream).await;
    assert!(
        matches!(r, Response::Success(_)),
        "LOGON not SUCCESS: {r:?}"
    );
}

/// One row keyed by field name, decoded off the wire.
type RowMap = BTreeMap<String, Value>;

/// Send `RUN` + `PULL`, return `(fields_in_emission_order, rows)`.
/// Each row is decoded back into a `BTreeMap` keyed by field name so
/// callers don't need to depend on the alphabetical column ordering
/// the executor uses today.
async fn run_pull(stream: &mut TcpStream, cypher: &str) -> (Vec<String>, Vec<RowMap>) {
    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String(cypher.into()),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(stream, &pack(&run)).await;

    // Head SUCCESS { fields: [...] }.
    let fields = match recv_msg(stream).await {
        Response::Success(meta) => match meta.get("fields") {
            Some(Value::List(items)) => items
                .iter()
                .filter_map(|v| match v {
                    Value::String(s) => Some(s.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            _ => panic!("head SUCCESS missing fields list"),
        },
        other => panic!("expected head SUCCESS, got {other:?}"),
    };

    // Demand-driven streaming: RECORDs arrive only after PULL. Ask for
    // everything and read RECORDs until the closing SUCCESS.
    let pull = Value::Struct {
        tag: struct_tag::PULL,
        fields: vec![Value::Map({
            let mut m = BTreeMap::new();
            m.insert("n".into(), Value::Int(-1));
            m
        })],
    };
    send_msg(stream, &pack(&pull)).await;
    let mut rows: Vec<RowMap> = Vec::new();
    loop {
        match recv_msg(stream).await {
            Response::Record(values) => {
                let mut row = BTreeMap::new();
                for (k, v) in fields.iter().cloned().zip(values) {
                    row.insert(k, v);
                }
                rows.push(row);
            }
            Response::Success(meta) => {
                assert!(
                    meta.contains_key("type"),
                    "missing type meta in closing SUCCESS"
                );
                return (fields, rows);
            }
            other => panic!("unexpected message during PULL stream: {other:?}"),
        }
        if rows.len() > 10_000 {
            panic!("runaway result set");
        }
    }
}

/// Send `RUN` + `PULL` and return `(fields, raw_record_values)` WITHOUT
/// re-keying by name.
///
/// [`run_pull`] zips fields with values into a map, which makes every test
/// blind to the one property Bolt actually guarantees: that `fields[i]` names
/// `record[i]`. A change that reorders the field list without reordering the
/// values would keep every existing Bolt test green while handing drivers
/// correctly-labelled headers over mismatched data.
async fn run_pull_positional(
    stream: &mut TcpStream,
    cypher: &str,
) -> (Vec<String>, Vec<Vec<Value>>) {
    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String(cypher.into()),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(stream, &pack(&run)).await;
    let fields = match recv_msg(stream).await {
        Response::Success(meta) => match meta.get("fields") {
            Some(Value::List(items)) => items
                .iter()
                .filter_map(|v| match v {
                    Value::String(s) => Some(s.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            _ => panic!("head SUCCESS missing fields list"),
        },
        other => panic!("expected head SUCCESS, got {other:?}"),
    };
    let pull = Value::Struct {
        tag: struct_tag::PULL,
        fields: vec![Value::Map({
            let mut m = BTreeMap::new();
            m.insert("n".into(), Value::Int(-1));
            m
        })],
    };
    send_msg(stream, &pack(&pull)).await;
    let mut rows: Vec<Vec<Value>> = Vec::new();
    loop {
        match recv_msg(stream).await {
            Response::Record(values) => rows.push(values),
            Response::Success(_) => return (fields, rows),
            other => panic!("unexpected message during PULL stream: {other:?}"),
        }
        if rows.len() > 10_000 {
            panic!("runaway result set");
        }
    }
}

async fn goodbye(stream: &mut TcpStream) {
    let bye = Value::Struct {
        tag: struct_tag::GOODBYE,
        fields: vec![],
    };
    send_msg(stream, &pack(&bye)).await;
}

async fn begin(stream: &mut TcpStream) {
    let msg = Value::Struct {
        tag: struct_tag::BEGIN,
        fields: vec![Value::Map(BTreeMap::new())],
    };
    send_msg(stream, &pack(&msg)).await;
    match recv_msg(stream).await {
        Response::Success(_) => {}
        other => panic!("BEGIN expected SUCCESS, got {other:?}"),
    }
}

async fn commit(stream: &mut TcpStream) {
    let msg = Value::Struct {
        tag: struct_tag::COMMIT,
        fields: vec![],
    };
    send_msg(stream, &pack(&msg)).await;
    match recv_msg(stream).await {
        Response::Success(_) => {}
        other => panic!("COMMIT expected SUCCESS, got {other:?}"),
    }
}

async fn rollback(stream: &mut TcpStream) {
    let msg = Value::Struct {
        tag: struct_tag::ROLLBACK,
        fields: vec![],
    };
    send_msg(stream, &pack(&msg)).await;
    match recv_msg(stream).await {
        Response::Success(_) => {}
        other => panic!("ROLLBACK expected SUCCESS, got {other:?}"),
    }
}

/// Boot a server on ephemeral ports and return the bound Bolt address plus
/// the server task handle. Mirrors the boilerplate in the older tests.
async fn boot_bolt(
    ns: &str,
    tx_timeout: Duration,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    boot_bolt_full(ns, tx_timeout, Duration::ZERO).await
}

/// Like [`boot_bolt`] but also sets the per-read-query timeout.
async fn boot_bolt_full(
    ns: &str,
    tx_timeout: Duration,
    query_timeout: Duration,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    boot_bolt_with_message_limit(
        ns,
        tx_timeout,
        query_timeout,
        DEFAULT_POST_AUTH_MESSAGE_BYTES,
    )
    .await
}

/// Like [`boot_bolt`] but with a finite query row cap.
async fn boot_bolt_row_cap(
    ns: &str,
    query_row_cap: usize,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    boot_bolt_config(
        ns,
        Duration::ZERO,
        Duration::ZERO,
        DEFAULT_POST_AUTH_MESSAGE_BYTES,
        query_row_cap,
    )
    .await
}

/// Like [`boot_bolt_full`] with an explicit authenticated-message ceiling.
/// Keeping the limit in `Config` makes the test deterministic without mutating
/// process-global environment variables while the integration suite runs in
/// parallel.
async fn boot_bolt_with_message_limit(
    ns: &str,
    tx_timeout: Duration,
    query_timeout: Duration,
    bolt_max_message_bytes: usize,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    boot_bolt_config(ns, tx_timeout, query_timeout, bolt_max_message_bytes, 0).await
}

/// Bottom-level boot: every knob the taxonomy/limit tests need.
async fn boot_bolt_config(
    ns: &str,
    tx_timeout: Duration,
    query_timeout: Duration,
    bolt_max_message_bytes: usize,
    query_row_cap: usize,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    boot_bolt_memory(
        ns,
        tx_timeout,
        query_timeout,
        bolt_max_message_bytes,
        query_row_cap,
        0,
    )
    .await
}

/// [`boot_bolt_config`] plus an explicit per-query working-memory budget
/// (`0` disables it), passed directly rather than through the environment
/// so parallel tests cannot see each other's setting.
async fn boot_bolt_memory(
    ns: &str,
    tx_timeout: Duration,
    query_timeout: Duration,
    bolt_max_message_bytes: usize,
    query_row_cap: usize,
    query_memory_max_bytes: usize,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let bolt_addr = reserve_addr();
    let http_addr = reserve_addr();

    let config = namidb_server::Config {
        store_uri: format!("memory://{ns}"),
        listen: http_addr,
        auth_token: Some("test-token".into()),
        auth_tokens_file: None,
        auth_tokens_reload_interval: std::time::Duration::ZERO,
        no_auth: false,
        backup_target_uri: None,
        group_commit_window: Duration::ZERO,
        #[cfg(feature = "jwt")]
        jwt: None,
        #[cfg(feature = "pdp")]
        pdp_url: None,
        flush_interval: Duration::ZERO,
        compaction_interval: Duration::ZERO,
        sweep_min_age: Duration::ZERO,
        sweep_superseded_min_age: Duration::ZERO,
        sweep_delete: false,
        restore_point_retention: Duration::ZERO,
        bolt_listen: Some(bolt_addr),
        bolt_max_message_bytes,
        bolt_tx_timeout: tx_timeout,
        query_timeout,
        write_timeout: query_timeout,
        query_row_cap,
        compaction_l0_trigger: 0,
        write_stall_l0: 0,
        write_stall_delay: Duration::ZERO,
        memtable_flush_bytes: 0,
        memtable_stall_bytes: 0,
        writer_lock_timeout: Duration::ZERO,
        tls_cert: None,
        tls_key: None,
        slow_query_threshold: Duration::ZERO,
        multi_tenant: false,
        default_namespace: ns.to_string(),
        max_namespaces: 100,
        namespace_idle_timeout: Duration::from_secs(3600),
        fence_policy: Default::default(),
        http_max_body_bytes: namidb_server::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
        http_request_timeout: None,
    };
    let task = tokio::spawn(async move {
        if let Err(e) =
            namidb_server::run_with_memory_limits(config, 0, query_memory_max_bytes).await
        {
            eprintln!("server exited: {e}");
        }
    });
    for _ in 0..50 {
        if TcpStream::connect(bolt_addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    (bolt_addr, task)
}

/// Boot a Bolt server whose auth comes from a JSON tokens file (per-token
/// roles). Writes `tokens_json` to a temp file the server reads at boot.
async fn boot_bolt_tokens(
    ns: &str,
    tokens_json: &str,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let tokens_path = std::env::temp_dir().join(format!("namidb-bolt-tokens-{ns}.json"));
    std::fs::write(&tokens_path, tokens_json).unwrap();

    let bolt_addr = reserve_addr();
    let http_addr = reserve_addr();

    let config = namidb_server::Config {
        store_uri: format!("memory://{ns}"),
        listen: http_addr,
        auth_token: None,
        auth_tokens_file: Some(tokens_path),
        no_auth: false,
        backup_target_uri: None,
        group_commit_window: Duration::ZERO,
        #[cfg(feature = "jwt")]
        jwt: None,
        #[cfg(feature = "pdp")]
        pdp_url: None,
        flush_interval: Duration::ZERO,
        compaction_interval: Duration::ZERO,
        sweep_min_age: Duration::ZERO,
        sweep_superseded_min_age: Duration::ZERO,
        sweep_delete: false,
        restore_point_retention: Duration::ZERO,
        bolt_listen: Some(bolt_addr),
        bolt_max_message_bytes: DEFAULT_POST_AUTH_MESSAGE_BYTES,
        bolt_tx_timeout: Duration::ZERO,
        query_timeout: Duration::ZERO,
        write_timeout: Duration::ZERO,
        query_row_cap: 0,
        compaction_l0_trigger: 0,
        write_stall_l0: 0,
        write_stall_delay: Duration::ZERO,
        memtable_flush_bytes: 0,
        memtable_stall_bytes: 0,
        writer_lock_timeout: Duration::ZERO,
        tls_cert: None,
        tls_key: None,
        slow_query_threshold: Duration::ZERO,
        multi_tenant: false,
        default_namespace: ns.to_string(),
        max_namespaces: 100,
        namespace_idle_timeout: Duration::from_secs(3600),
        fence_policy: Default::default(),
        auth_tokens_reload_interval: std::time::Duration::ZERO,
        http_max_body_bytes: namidb_server::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
        http_request_timeout: None,
    };
    let task = tokio::spawn(async move {
        if let Err(e) = namidb_server::run(config).await {
            eprintln!("server exited: {e}");
        }
    });
    for _ in 0..50 {
        if TcpStream::connect(bolt_addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    (bolt_addr, task)
}

#[tokio::test]
async fn configured_bolt_limit_returns_failure_without_stopping_listener() {
    let max_bytes = 1024;
    let (bolt_addr, task) = boot_bolt_with_message_limit(
        "bolt-message-limit",
        Duration::ZERO,
        Duration::ZERO,
        max_bytes,
    )
    .await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String("RETURN 1 AS ok".into()),
            Value::Map(BTreeMap::from([(
                "oversized".into(),
                Value::String("x".repeat(max_bytes * 2)),
            )])),
            Value::Map(BTreeMap::new()),
        ],
    };
    let body = pack(&run);
    assert!(body.len() > max_bytes);
    send_msg(&mut stream, &body).await;

    let failure = tokio::time::timeout(Duration::from_secs(5), recv_msg(&mut stream))
        .await
        .expect("server did not return oversized-message diagnostic");
    let meta = match failure {
        Response::Failure(meta) => meta,
        other => panic!("oversized authenticated RUN must return FAILURE, got {other:?}"),
    };
    assert_eq!(
        meta.get("code"),
        Some(&Value::String(
            "Neo.ClientError.Request.Invalid".to_string()
        ))
    );
    let message = match meta.get("message") {
        Some(Value::String(message)) => message,
        other => panic!("FAILURE missing diagnostic message: {other:?}"),
    };
    assert!(message.contains("NAMIDB_BOLT_MAX_MESSAGE_BYTES"));
    assert!(message.contains(&max_bytes.to_string()));
    assert!(message.contains("smaller batches"));

    // The rejected frame cannot be resumed, so its connection closes after
    // the flushed FAILURE. The listener itself must remain available.
    let mut one = [0_u8; 1];
    let read = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut one))
        .await
        .expect("oversized connection was not closed")
        .expect("read after FAILURE");
    assert_eq!(read, 0);
    assert!(
        TcpStream::connect(bolt_addr).await.is_ok(),
        "one oversized client must not stop the Bolt listener"
    );

    task.abort();
}

#[tokio::test]
async fn default_bolt_limit_accepts_2000_rows_of_1024d_vectors() {
    let (bolt_addr, task) = boot_bolt("bolt-vector-batch-2000", Duration::ZERO).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    let body = pack_vector_batch_run(2_000, 1_024);
    assert!(
        body.len() > 16 * 1024 * 1024,
        "regression payload must exceed the historical 16 MiB cap; got {}",
        body.len()
    );
    assert!(
        body.len() < DEFAULT_POST_AUTH_MESSAGE_BYTES,
        "regression payload must fit the production default; got {}",
        body.len()
    );
    send_msg(&mut stream, &body).await;

    let fields = match tokio::time::timeout(Duration::from_secs(20), recv_msg(&mut stream))
        .await
        .expect("2,000×1,024 RUN timed out")
    {
        Response::Success(meta) => match meta.get("fields") {
            Some(Value::List(fields)) => fields.clone(),
            other => panic!("RUN SUCCESS missing fields: {other:?}"),
        },
        other => panic!("2,000×1,024 RUN must be accepted, got {other:?}"),
    };
    assert_eq!(fields, vec![Value::String("ok".into())]);

    let pull = Value::Struct {
        tag: struct_tag::PULL,
        fields: vec![Value::Map(BTreeMap::from([("n".into(), Value::Int(-1))]))],
    };
    send_msg(&mut stream, &pack(&pull)).await;
    assert_eq!(
        recv_msg(&mut stream).await,
        Response::Record(vec![Value::Int(1)])
    );
    assert!(matches!(recv_msg(&mut stream).await, Response::Success(_)));

    goodbye(&mut stream).await;
    stream.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_search_vector_filter_map_is_public_and_applies_before_k() {
    // Regression for the exact public/Bolt spelling. `YIELD node WHERE ...`
    // is not the filter surface: the predicate belongs in search.vector's
    // argument map, and must be applied before k so the farther live document
    // is not starved by nearer excluded documents.
    let (bolt_addr, task) = boot_bolt("bolt-vector-filter", Duration::ZERO).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    for query in [
        "CREATE (:Doc {title: 'near-dead', vigente: false, embedding: vector([1.0, 0.0])})",
        "CREATE (:Doc {title: 'near-dead-2', vigente: false, embedding: vector([0.99, 0.01])})",
        "CREATE (:Doc {title: 'far-live', vigente: true, embedding: vector([0.0, 1.0])})",
    ] {
        let _ = run_pull(&mut stream, query).await;
    }

    let (_, rows) = run_pull(
        &mut stream,
        "CALL search.vector({\
             label: 'Doc', property: 'embedding', query: [1.0, 0.0], k: 1, \
             filter: {vigente: true}\
         }) YIELD node, score \
         RETURN node.title AS title",
    )
    .await;
    assert_eq!(rows.len(), 1, "filter must be accepted on the Bolt path");
    assert_eq!(
        rows[0].get("title"),
        Some(&Value::String("far-live".into())),
        "k=1 is taken after filtering, not before"
    );

    goodbye(&mut stream).await;
    stream.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_read_only_token_cannot_write() {
    let tokens = r#"{ "tokens": [
        { "name": "reader", "token": "rkey", "role": "read-only" },
        { "name": "writer", "token": "wkey", "role": "read-write" }
    ] }"#;
    let (bolt_addr, task) = boot_bolt_tokens("bolt-ro", tokens).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    // LOGON with the read-only token succeeds (the helper asserts SUCCESS), so
    // the token authenticates — reads would be served. A write must not be.
    hello_and_logon(&mut stream, "rkey").await;

    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String("CREATE (:Person {name: 'x'})".into()),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(&mut stream, &pack(&run)).await;
    match recv_msg(&mut stream).await {
        Response::Failure(meta) => assert_eq!(
            meta.get("code").cloned(),
            Some(Value::String("Neo.ClientError.Security.Forbidden".into())),
            "a read-only write must fail with the forbidden code, meta: {meta:?}"
        ),
        other => panic!("a read-only write must fail, got {other:?}"),
    }

    stream.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_create_then_match_roundtrip() {
    // Bind on an ephemeral port.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new("info"))
        .with_test_writer()
        .try_init();

    let bolt_addr = reserve_addr();
    let http_addr = reserve_addr();

    let config = namidb_server::Config {
        store_uri: "memory://bolt-test".into(),
        listen: http_addr,
        auth_token: Some("test-token".into()),
        auth_tokens_file: None,
        auth_tokens_reload_interval: std::time::Duration::ZERO,
        no_auth: false,
        backup_target_uri: None,
        group_commit_window: Duration::ZERO,
        #[cfg(feature = "jwt")]
        jwt: None,
        #[cfg(feature = "pdp")]
        pdp_url: None,
        flush_interval: Duration::ZERO,
        compaction_interval: Duration::ZERO,
        sweep_min_age: Duration::ZERO,
        sweep_superseded_min_age: Duration::ZERO,
        sweep_delete: false,
        restore_point_retention: Duration::ZERO,
        bolt_listen: Some(bolt_addr),
        bolt_max_message_bytes: DEFAULT_POST_AUTH_MESSAGE_BYTES,
        bolt_tx_timeout: Duration::ZERO,
        query_timeout: Duration::ZERO,
        write_timeout: Duration::ZERO,
        query_row_cap: 0,
        compaction_l0_trigger: 0,
        write_stall_l0: 0,
        write_stall_delay: Duration::ZERO,
        memtable_flush_bytes: 0,
        memtable_stall_bytes: 0,
        writer_lock_timeout: Duration::ZERO,
        tls_cert: None,
        tls_key: None,
        slow_query_threshold: Duration::ZERO,
        multi_tenant: false,
        default_namespace: "bolt-test".to_string(),
        max_namespaces: 100,
        namespace_idle_timeout: Duration::from_secs(3600),
        fence_policy: Default::default(),
        http_max_body_bytes: namidb_server::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
        http_request_timeout: None,
    };

    let server_task = tokio::spawn(async move {
        if let Err(e) = namidb_server::run(config).await {
            eprintln!("server exited: {e}");
        }
    });

    // Give the server a beat to bind both listeners. We could poll
    // /v0/health but the bolt path is what we want to drive.
    for _ in 0..50 {
        if TcpStream::connect(bolt_addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    // 1) CREATE: returns one row with name = "Alice".
    let (_fields, rows) = run_pull(
        &mut stream,
        "CREATE (a:Person {name: 'Alice', age: 30}) RETURN a.name AS name",
    )
    .await;
    assert_eq!(rows.len(), 1, "CREATE returned {} rows", rows.len());
    assert_eq!(rows[0].get("name"), Some(&Value::String("Alice".into())));

    // 2) MATCH the just-written node.
    let (fields, rows) = run_pull(
        &mut stream,
        "MATCH (p:Person) RETURN p.name AS name, p.age AS age",
    )
    .await;
    assert_eq!(rows.len(), 1, "MATCH returned {} rows", rows.len());
    assert!(fields.iter().any(|f| f == "name"));
    assert!(fields.iter().any(|f| f == "age"));
    assert_eq!(rows[0].get("name"), Some(&Value::String("Alice".into())));
    assert_eq!(rows[0].get("age"), Some(&Value::Int(30)));

    goodbye(&mut stream).await;
    stream.shutdown().await.ok();

    server_task.abort();
}

#[tokio::test]
async fn bolt_bad_token_yields_failure() {
    let bolt_addr = reserve_addr();
    let http_addr = reserve_addr();

    let config = namidb_server::Config {
        store_uri: "memory://bolt-bad-auth".into(),
        listen: http_addr,
        auth_token: Some("correct-token".into()),
        auth_tokens_file: None,
        auth_tokens_reload_interval: std::time::Duration::ZERO,
        no_auth: false,
        backup_target_uri: None,
        group_commit_window: Duration::ZERO,
        #[cfg(feature = "jwt")]
        jwt: None,
        #[cfg(feature = "pdp")]
        pdp_url: None,
        flush_interval: Duration::ZERO,
        compaction_interval: Duration::ZERO,
        sweep_min_age: Duration::ZERO,
        sweep_superseded_min_age: Duration::ZERO,
        sweep_delete: false,
        restore_point_retention: Duration::ZERO,
        bolt_listen: Some(bolt_addr),
        bolt_max_message_bytes: DEFAULT_POST_AUTH_MESSAGE_BYTES,
        bolt_tx_timeout: Duration::ZERO,
        query_timeout: Duration::ZERO,
        write_timeout: Duration::ZERO,
        query_row_cap: 0,
        compaction_l0_trigger: 0,
        write_stall_l0: 0,
        write_stall_delay: Duration::ZERO,
        memtable_flush_bytes: 0,
        memtable_stall_bytes: 0,
        writer_lock_timeout: Duration::ZERO,
        tls_cert: None,
        tls_key: None,
        slow_query_threshold: Duration::ZERO,
        multi_tenant: false,
        default_namespace: "bolt-bad-auth".to_string(),
        max_namespaces: 100,
        namespace_idle_timeout: Duration::from_secs(3600),
        fence_policy: Default::default(),
        http_max_body_bytes: namidb_server::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
        http_request_timeout: None,
    };

    let server_task = tokio::spawn(async move {
        let _ = namidb_server::run(config).await;
    });

    for _ in 0..50 {
        if TcpStream::connect(bolt_addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect");
    handshake(&mut stream).await;

    // HELLO {} succeeds (v5 splits auth).
    let hello = Value::Struct {
        tag: struct_tag::HELLO,
        fields: vec![Value::Map(BTreeMap::new())],
    };
    send_msg(&mut stream, &pack(&hello)).await;
    let _ = recv_msg(&mut stream).await;

    // LOGON with wrong token: FAILURE.
    let logon = Value::Struct {
        tag: struct_tag::LOGON,
        fields: vec![Value::Map({
            let mut m = BTreeMap::new();
            m.insert("scheme".into(), Value::String("bearer".into()));
            m.insert("credentials".into(), Value::String("wrong".into()));
            m
        })],
    };
    send_msg(&mut stream, &pack(&logon)).await;
    let r = recv_msg(&mut stream).await;
    match r {
        Response::Failure(meta) => {
            let code = meta.get("code").cloned();
            assert_eq!(
                code,
                Some(Value::String(
                    "Neo.ClientError.Security.Unauthorized".into()
                )),
                "wrong error code: {code:?}"
            );
        }
        other => panic!("expected FAILURE, got {other:?}"),
    }

    server_task.abort();
}

/// Like [`run_pull`], but issues a single `PULL` and drains every
/// buffered `RECORD` up to the closing `SUCCESS`. Safe for result sets
/// of any size (including zero rows), where the per-record `PULL` loop
/// in `run_pull` would over-send.
async fn pull_all(stream: &mut TcpStream, cypher: &str) -> (Vec<String>, Vec<RowMap>) {
    pull_all_on(stream, cypher, None).await
}

/// Like [`pull_all`] but with the Bolt `db` routing field in RUN's extra —
/// what an official driver sends for `session(database="...")`.
async fn pull_all_on(
    stream: &mut TcpStream,
    cypher: &str,
    db: Option<&str>,
) -> (Vec<String>, Vec<RowMap>) {
    let mut extra = BTreeMap::new();
    if let Some(db) = db {
        extra.insert("db".to_string(), Value::String(db.into()));
    }
    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String(cypher.into()),
            Value::Map(BTreeMap::new()),
            Value::Map(extra),
        ],
    };
    send_msg(stream, &pack(&run)).await;

    let fields = match recv_msg(stream).await {
        Response::Success(meta) => match meta.get("fields") {
            Some(Value::List(items)) => items
                .iter()
                .filter_map(|v| match v {
                    Value::String(s) => Some(s.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        },
        other => panic!("expected head SUCCESS, got {other:?}"),
    };

    let pull = Value::Struct {
        tag: struct_tag::PULL,
        fields: vec![Value::Map({
            let mut m = BTreeMap::new();
            m.insert("n".into(), Value::Int(-1));
            m
        })],
    };
    send_msg(stream, &pack(&pull)).await;

    let mut rows: Vec<RowMap> = Vec::new();
    loop {
        match recv_msg(stream).await {
            Response::Record(values) => {
                let mut row = BTreeMap::new();
                for (k, v) in fields.iter().cloned().zip(values) {
                    row.insert(k, v);
                }
                rows.push(row);
            }
            Response::Success(_) => return (fields, rows),
            other => panic!("unexpected message draining PULL: {other:?}"),
        }
    }
}

#[tokio::test]
async fn bolt_memgraph_introspection_populates_schema() {
    // A Memgraph-flavoured GUI (e.g. G.V()/gdotv) fires schema
    // procedures on connect. The Cypher parser has no CALL clause, so
    // the `introspect` shim must answer them from the live snapshot
    // before the parser would reject them as a syntax error.
    let bolt_addr = reserve_addr();
    let http_addr = reserve_addr();

    let config = namidb_server::Config {
        store_uri: "memory://bolt-introspect".into(),
        listen: http_addr,
        auth_token: Some("test-token".into()),
        auth_tokens_file: None,
        auth_tokens_reload_interval: std::time::Duration::ZERO,
        no_auth: false,
        backup_target_uri: None,
        group_commit_window: Duration::ZERO,
        #[cfg(feature = "jwt")]
        jwt: None,
        #[cfg(feature = "pdp")]
        pdp_url: None,
        flush_interval: Duration::ZERO,
        compaction_interval: Duration::ZERO,
        sweep_min_age: Duration::ZERO,
        sweep_superseded_min_age: Duration::ZERO,
        sweep_delete: false,
        restore_point_retention: Duration::ZERO,
        bolt_listen: Some(bolt_addr),
        bolt_max_message_bytes: DEFAULT_POST_AUTH_MESSAGE_BYTES,
        bolt_tx_timeout: Duration::ZERO,
        query_timeout: Duration::ZERO,
        write_timeout: Duration::ZERO,
        query_row_cap: 0,
        compaction_l0_trigger: 0,
        write_stall_l0: 0,
        write_stall_delay: Duration::ZERO,
        memtable_flush_bytes: 0,
        memtable_stall_bytes: 0,
        writer_lock_timeout: Duration::ZERO,
        tls_cert: None,
        tls_key: None,
        slow_query_threshold: Duration::ZERO,
        multi_tenant: false,
        default_namespace: "bolt-introspect".to_string(),
        max_namespaces: 100,
        namespace_idle_timeout: Duration::from_secs(3600),
        fence_policy: Default::default(),
        http_max_body_bytes: namidb_server::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
        http_request_timeout: None,
    };
    let server_task = tokio::spawn(async move {
        let _ = namidb_server::run(config).await;
    });
    for _ in 0..50 {
        if TcpStream::connect(bolt_addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    // Seed a small graph with ad-hoc (schemaless) properties and one
    // edge connecting two distinct labels.
    pull_all(&mut stream, "CREATE (a:Person {name: 'Alice', age: 30})").await;
    pull_all(&mut stream, "CREATE (c:Company {name: 'NamiDB'})").await;
    pull_all(
        &mut stream,
        "MATCH (a:Person {name:'Alice'}),(c:Company {name:'NamiDB'}) CREATE (a)-[:WORKS_AT]->(c)",
    )
    .await;

    // schema.node_type_properties(): one row per (label, property),
    // surfacing the sampled schemaless types.
    let (fields, rows) = pull_all(&mut stream, "CALL schema.node_type_properties() YIELD *").await;
    assert!(fields.iter().any(|f| f == "nodeLabels"));
    assert!(fields.iter().any(|f| f == "propertyName"));
    assert!(fields.iter().any(|f| f == "propertyTypes"));
    let person_name = rows
        .iter()
        .find(|r| {
            r.get("propertyName") == Some(&Value::String("name".into()))
                && matches!(
                    r.get("nodeLabels"),
                    Some(Value::List(l)) if l.contains(&Value::String("Person".into()))
                )
        })
        .expect("Person.name row present");
    assert_eq!(
        person_name.get("propertyTypes"),
        Some(&Value::String("String".into())),
    );

    // meta_util.schema(): a single row whose `schema` map carries the
    // node and relationship lists G.V() renders.
    let (_f, rows) = pull_all(&mut stream, "CALL meta_util.schema() YIELD *;").await;
    assert_eq!(rows.len(), 1, "meta_util.schema must return one row");
    let schema = match rows[0].get("schema") {
        Some(Value::Map(m)) => m,
        other => panic!("schema column not a map: {other:?}"),
    };
    let nodes = match schema.get("nodes") {
        Some(Value::List(l)) => l,
        other => panic!("nodes not a list: {other:?}"),
    };
    assert_eq!(nodes.len(), 2, "expected Person + Company node types");
    let rels = match schema.get("relationships") {
        Some(Value::List(l)) => l,
        other => panic!("relationships not a list: {other:?}"),
    };
    assert_eq!(rels.len(), 1, "expected one WORKS_AT edge type");

    // The edge's start/end must reference ids that exist in `nodes` so
    // the client can resolve endpoint labels.
    let node_ids: std::collections::BTreeSet<i64> = nodes
        .iter()
        .filter_map(|n| match n {
            Value::Map(m) => match m.get("id") {
                Some(Value::Int(i)) => Some(*i),
                _ => None,
            },
            _ => None,
        })
        .collect();
    let rel = match &rels[0] {
        Value::Map(m) => m,
        other => panic!("rel not a map: {other:?}"),
    };
    for key in ["start", "end"] {
        match rel.get(key) {
            Some(Value::Int(i)) => assert!(node_ids.contains(i), "{key} {i} dangling"),
            other => panic!("{key} not an int: {other:?}"),
        }
    }
    assert_eq!(rel.get("label"), Some(&Value::String("WORKS_AT".into())));

    // rel_type_properties() lists the edge type.
    let (_f, rows) = pull_all(&mut stream, "CALL schema.rel_type_properties() YIELD *").await;
    assert!(
        rows.iter()
            .any(|r| r.get("relType") == Some(&Value::String(":`WORKS_AT`".into()))),
        "WORKS_AT not listed by rel_type_properties: {rows:?}"
    );

    goodbye(&mut stream).await;
    stream.shutdown().await.ok();
    server_task.abort();
}

#[tokio::test]
async fn bolt_rollback_discards_write() {
    let (bolt_addr, task) = boot_bolt("bolt-tx-rollback", Duration::ZERO).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    begin(&mut stream).await;
    // The write executes and returns its row inside the transaction.
    let (_f, rows) = pull_all(
        &mut stream,
        "CREATE (a:Person {name: 'Zoe'}) RETURN a.name AS name",
    )
    .await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("name"), Some(&Value::String("Zoe".into())));

    rollback(&mut stream).await;

    // After ROLLBACK the write must be gone (this is what was broken: the
    // per-RUN commit made it durable before ROLLBACK was ever seen).
    let (_f, rows) = pull_all(
        &mut stream,
        "MATCH (p:Person {name: 'Zoe'}) RETURN p.name AS name",
    )
    .await;
    assert!(
        rows.is_empty(),
        "ROLLBACK must discard the write, got {rows:?}"
    );

    goodbye(&mut stream).await;
    stream.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_commit_persists_write() {
    let (bolt_addr, task) = boot_bolt("bolt-tx-commit", Duration::ZERO).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    begin(&mut stream).await;
    let (_f, rows) = pull_all(
        &mut stream,
        "CREATE (a:Person {name: 'Yan'}) RETURN a.name AS name",
    )
    .await;
    assert_eq!(rows.len(), 1);
    commit(&mut stream).await;

    let (_f, rows) = pull_all(
        &mut stream,
        "MATCH (p:Person {name: 'Yan'}) RETURN p.name AS name",
    )
    .await;
    assert_eq!(rows.len(), 1, "COMMIT must persist the write");
    assert_eq!(rows[0].get("name"), Some(&Value::String("Yan".into())));

    goodbye(&mut stream).await;
    stream.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_multi_statement_commit_is_atomic() {
    let (bolt_addr, task) = boot_bolt("bolt-tx-multi", Duration::ZERO).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    // Two statements in one transaction, then commit: both must land.
    begin(&mut stream).await;
    pull_all(&mut stream, "CREATE (a:Person {name: 'Ann'})").await;
    pull_all(&mut stream, "CREATE (a:Person {name: 'Ben'})").await;
    commit(&mut stream).await;

    let (_f, rows) = pull_all(&mut stream, "MATCH (p:Person) RETURN p.name AS name").await;
    assert_eq!(rows.len(), 2, "both committed creates must be visible");

    // A third create rolled back must NOT appear, and must not disturb the
    // two committed rows.
    begin(&mut stream).await;
    pull_all(&mut stream, "CREATE (a:Person {name: 'Cara'})").await;
    rollback(&mut stream).await;

    let (_f, rows) = pull_all(&mut stream, "MATCH (p:Person) RETURN p.name AS name").await;
    assert_eq!(rows.len(), 2, "rolled-back create must not appear");

    goodbye(&mut stream).await;
    stream.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_in_tx_read_sees_own_staged_write() {
    // RFC-026 read-your-own-writes: a read in statement N of a transaction
    // must see what statements 1..N-1 staged, while other sessions (on the
    // committed snapshot) must NOT see the uncommitted work.
    let (bolt_addr, task) = boot_bolt("bolt-tx-ryow", Duration::ZERO).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    begin(&mut stream).await;
    // Statement 1: stage a node, no commit.
    pull_all(&mut stream, "CREATE (a:Person {name: 'Uma'})").await;
    // Statement 2: a read in the SAME transaction sees the staged node.
    // Before read-your-own-writes this returned zero rows.
    let (_f, rows) = pull_all(
        &mut stream,
        "MATCH (p:Person {name: 'Uma'}) RETURN p.name AS name",
    )
    .await;
    assert_eq!(
        rows.len(),
        1,
        "an in-tx read must see the tx's own staged write"
    );
    assert_eq!(rows[0].get("name"), Some(&Value::String("Uma".into())));

    // Isolation: a second connection reads the committed snapshot and must
    // not observe the still-uncommitted node. (A read never needs the writer
    // lock that the open transaction holds.)
    let mut other = TcpStream::connect(bolt_addr).await.expect("connect other");
    handshake(&mut other).await;
    hello_and_logon(&mut other, "test-token").await;
    let (_f, rows2) = pull_all(&mut other, "MATCH (p:Person) RETURN p.name AS name").await;
    assert!(
        rows2.is_empty(),
        "an uncommitted staged write must not be visible to other sessions, got {rows2:?}"
    );
    goodbye(&mut other).await;
    other.shutdown().await.ok();

    commit(&mut stream).await;
    goodbye(&mut stream).await;
    stream.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_in_tx_read_sees_own_staged_edge() {
    // RFC-026 edge overlay: a traversal in statement N of a transaction must
    // see an edge that statements 1..N-1 staged, while another session on the
    // committed snapshot must not. This is the edge counterpart of
    // `bolt_in_tx_read_sees_own_staged_write`.
    let (bolt_addr, task) = boot_bolt("bolt-tx-ryow-edge", Duration::ZERO).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    begin(&mut stream).await;
    // Statement 1: stage two nodes and an edge between them, no commit.
    pull_all(
        &mut stream,
        "CREATE (a:Person {name: 'Uma'})-[:KNOWS]->(b:Person {name: 'Ivo'})",
    )
    .await;
    // Statement 2: a traversal in the SAME transaction follows the staged
    // edge. Before the edge overlay this returned zero rows.
    let (_f, rows) = pull_all(
        &mut stream,
        "MATCH (:Person {name: 'Uma'})-[:KNOWS]->(x) RETURN x.name AS name",
    )
    .await;
    assert_eq!(
        rows.len(),
        1,
        "an in-tx traversal must see the tx's own staged edge"
    );
    assert_eq!(rows[0].get("name"), Some(&Value::String("Ivo".into())));

    // Isolation: a second connection reads the committed snapshot and must
    // not observe the still-uncommitted edge (nor its endpoints).
    let mut other = TcpStream::connect(bolt_addr).await.expect("connect other");
    handshake(&mut other).await;
    hello_and_logon(&mut other, "test-token").await;
    let (_f, rows2) = pull_all(
        &mut other,
        "MATCH (:Person)-[:KNOWS]->(x) RETURN x.name AS name",
    )
    .await;
    assert!(
        rows2.is_empty(),
        "an uncommitted staged edge must not be visible to other sessions, got {rows2:?}"
    );
    goodbye(&mut other).await;
    other.shutdown().await.ok();

    commit(&mut stream).await;
    goodbye(&mut stream).await;
    stream.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_read_query_times_out() {
    // A 1ns read budget: the deadline (now + 1ns) is already past by the
    // time the executor reaches its first operator guard, so a read RUN
    // fails with a timeout instead of returning rows. Planning alone takes
    // far longer than a nanosecond, so this is deterministic.
    let (bolt_addr, task) =
        boot_bolt_full("bolt-qtimeout", Duration::ZERO, Duration::from_nanos(1)).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String("MATCH (p:Person) RETURN p".into()),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(&mut stream, &pack(&run)).await;
    let resp = recv_msg(&mut stream).await;
    let meta = match resp {
        Response::Failure(meta) => meta,
        other => panic!("a read past its 1ns budget must fail, got {other:?}"),
    };
    // The typed taxonomy: a timeout is its own ClientError class (a re-run
    // would time out again, so drivers must NOT auto-retry it), never the
    // Statement.ArgumentError bucket a malformed query gets.
    assert_eq!(
        meta.get("code"),
        Some(&Value::String(
            "Neo.ClientError.Transaction.TransactionTimedOut".into()
        )),
        "timeout FAILURE code: {meta:?}"
    );

    // Session is FAILED after the error; just drop the connection.
    stream.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_row_cap_failure_has_resource_limit_code() {
    // Row cap 1: any two-row read exceeds it deterministically.
    let (bolt_addr, task) = boot_bolt_row_cap("bolt-rowcap", 1).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    for query in [
        "CREATE (:Person {name: 'Ada'})",
        "CREATE (:Person {name: 'Bo'})",
    ] {
        pull_all(&mut stream, query).await;
    }

    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String("MATCH (p:Person) RETURN p.name AS name".into()),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(&mut stream, &pack(&run)).await;
    let resp = recv_msg(&mut stream).await;
    let meta = match resp {
        Response::Failure(meta) => meta,
        other => panic!("a read past the row cap must fail, got {other:?}"),
    };
    assert_eq!(
        meta.get("code"),
        Some(&Value::String(
            "Neo.ClientError.Statement.ResourceLimitExceeded".into()
        )),
        "row-cap FAILURE code: {meta:?}"
    );
    match meta.get("message") {
        Some(Value::String(message)) => {
            assert!(message.contains("row cap"), "message: {message}")
        }
        other => panic!("FAILURE missing message: {other:?}"),
    }

    stream.shutdown().await.ok();
    task.abort();
}

/// #203: a read whose working set outgrows the per-query budget fails with a
/// typed, non-retryable FAILURE instead of growing until the process is
/// OOM-killed, and the server keeps serving.
#[tokio::test]
async fn bolt_query_memory_budget_failure_is_a_resource_limit() {
    let (bolt_addr, task) = boot_bolt_memory(
        "bolt-query-memory",
        Duration::ZERO,
        Duration::ZERO,
        DEFAULT_POST_AUTH_MESSAGE_BYTES,
        1_000_000,
        64 * 1024 * 1024,
    )
    .await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String("UNWIND range(1, 600000) AS i RETURN i, toString(i) AS s".into()),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(&mut stream, &pack(&run)).await;
    let meta = match recv_msg(&mut stream).await {
        Response::Failure(meta) => meta,
        other => panic!("a read past the memory budget must fail, got {other:?}"),
    };
    assert_eq!(
        meta.get("code"),
        Some(&Value::String(
            "Neo.ClientError.Statement.ResourceLimitExceeded".into()
        )),
        "memory-budget FAILURE code: {meta:?}"
    );
    match meta.get("message") {
        Some(Value::String(message)) => assert!(
            message.contains("working-memory budget"),
            "message: {message}"
        ),
        other => panic!("FAILURE missing message: {other:?}"),
    }

    let reset = Value::Struct {
        tag: struct_tag::RESET,
        fields: vec![],
    };
    send_msg(&mut stream, &pack(&reset)).await;
    match recv_msg(&mut stream).await {
        Response::Success(_) => {}
        other => panic!("RESET should recover to READY, got {other:?}"),
    }
    // Same connection, same process: a query that fits still runs.
    let (_fields, rows) = pull_all(&mut stream, "UNWIND range(1, 1000) AS i RETURN i").await;
    assert_eq!(rows.len(), 1000);

    stream.shutdown().await.ok();
    task.abort();
}

/// Bolt >= 5.7: FAILURE carries real GQL fields per family instead of the
/// driver-side 50N42 polyfill; <= 5.4 keeps the exact two-key shape (the
/// other tests in this file pin 5.4 and assert that implicitly).
#[tokio::test]
async fn bolt_57_failure_carries_gql_status() {
    let (bolt_addr, task) = boot_bolt_row_cap("bolt-gql", 1).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake_v57(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    for query in [
        "CREATE (:Person {name: 'Ada'})",
        "CREATE (:Person {name: 'Bo'})",
    ] {
        pull_all(&mut stream, query).await;
    }
    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String("MATCH (p:Person) RETURN p.name AS name".into()),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(&mut stream, &pack(&run)).await;
    let meta = match recv_msg(&mut stream).await {
        Response::Failure(meta) => meta,
        other => panic!("expected FAILURE, got {other:?}"),
    };
    // 5.7 renamed the code key; official drivers read `neo4j_code` only.
    for key in ["neo4j_code", "code"] {
        assert_eq!(
            meta.get(key),
            Some(&Value::String(
                "Neo.ClientError.Statement.ResourceLimitExceeded".into()
            )),
            "{key} missing: {meta:?}"
        );
    }
    assert_eq!(
        meta.get("gql_status"),
        Some(&Value::String("54000".into())),
        "row cap must map to the result-limit GQL family: {meta:?}"
    );
    assert!(
        matches!(meta.get("description"), Some(Value::String(d)) if d.starts_with("error: ")),
        "description missing: {meta:?}"
    );
    match meta.get("diagnostic_record") {
        Some(Value::Map(diag)) => {
            assert!(diag.contains_key("OPERATION"), "{diag:?}");
            assert!(diag.contains_key("CURRENT_SCHEMA"), "{diag:?}");
        }
        other => panic!("diagnostic_record missing: {other:?}"),
    }

    stream.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_write_query_times_out() {
    // A 1ns write budget: the deadline (now + 1ns) is already past by the
    // time the write executor reaches its first per-row guard, so an
    // auto-commit write RUN fails with a timeout and commits nothing.
    // `boot_bolt_full` sets the write budget equal to the read budget.
    let (bolt_addr, task) =
        boot_bolt_full("bolt-wtimeout", Duration::ZERO, Duration::from_nanos(1)).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String("CREATE (p:Person {name: 'Ada'})".into()),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(&mut stream, &pack(&run)).await;
    let resp = recv_msg(&mut stream).await;
    assert!(
        matches!(resp, Response::Failure(_)),
        "a write past its 1ns budget must fail, got {resp:?}"
    );

    // Session is FAILED after the error; just drop the connection.
    stream.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_idle_transaction_times_out_and_releases_writer() {
    // A short idle timeout keeps the test fast.
    let (bolt_addr, task) = boot_bolt("bolt-tx-timeout", Duration::from_millis(300)).await;

    // Connection A: open a transaction, stage a write, then go idle. The
    // server must roll it back (releasing the writer) and fail it.
    let mut a = TcpStream::connect(bolt_addr).await.expect("connect a");
    handshake(&mut a).await;
    hello_and_logon(&mut a, "test-token").await;
    begin(&mut a).await;
    pull_all(&mut a, "CREATE (p:Person {name: 'Idle'})").await;
    let timed_out = recv_msg(&mut a).await;
    assert!(
        matches!(timed_out, Response::Failure(_)),
        "an idle open transaction should be failed by the server, got {timed_out:?}"
    );

    // Connection B: a WRITE must succeed — if A still held the writer lock
    // this would block forever — and only B's node exists (A's was rolled
    // back).
    let mut b = TcpStream::connect(bolt_addr).await.expect("connect b");
    handshake(&mut b).await;
    hello_and_logon(&mut b, "test-token").await;
    pull_all(&mut b, "CREATE (p:Person {name: 'After'})").await;
    let (_f, rows) = pull_all(&mut b, "MATCH (p:Person) RETURN p.name AS name").await;
    assert_eq!(
        rows.len(),
        1,
        "only the post-timeout write should exist, got {rows:?}"
    );
    assert_eq!(rows[0].get("name"), Some(&Value::String("After".into())));

    goodbye(&mut b).await;
    a.shutdown().await.ok();
    b.shutdown().await.ok();
    task.abort();
}

#[tokio::test]
async fn bolt_failed_in_tx_statement_releases_writer() {
    // A statement that fails inside an explicit transaction (here a parse
    // error; a mid-tx query/write timeout takes the same path) must not leave
    // the transaction pinning the global writer. No tx idle timeout is set, so
    // the writer has to be freed by the failure and the client's RESET — not by
    // the idle-timeout fallback that bolt_idle_transaction_* relies on.
    let (bolt_addr, task) = boot_bolt("bolt-tx-fail-release", Duration::ZERO).await;

    // Connection A: BEGIN, then run a statement that cannot parse. The in-tx
    // RUN fails and the session goes FAILED with the transaction still holding
    // the writer it took at BEGIN.
    let mut a = TcpStream::connect(bolt_addr).await.expect("connect a");
    handshake(&mut a).await;
    hello_and_logon(&mut a, "test-token").await;
    begin(&mut a).await;
    let bad = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String("this is not valid cypher !!!".into()),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(&mut a, &pack(&bad)).await;
    let resp = recv_msg(&mut a).await;
    assert!(
        matches!(resp, Response::Failure(_)),
        "an unparseable in-tx statement must fail, got {resp:?}"
    );
    // RESET recovers the FAILED session to READY. The writer must already be
    // free; before the fix it stayed pinned for the life of the connection.
    let reset = Value::Struct {
        tag: struct_tag::RESET,
        fields: vec![],
    };
    send_msg(&mut a, &pack(&reset)).await;
    match recv_msg(&mut a).await {
        Response::Success(_) => {}
        other => panic!("RESET should recover to READY, got {other:?}"),
    }

    // Connection B: a WRITE must complete without blocking — if A still held
    // the writer this hangs until the harness kills the test. The aborted tx
    // staged nothing, so only B's node exists.
    let mut b = TcpStream::connect(bolt_addr).await.expect("connect b");
    handshake(&mut b).await;
    hello_and_logon(&mut b, "test-token").await;
    pull_all(&mut b, "CREATE (p:Person {name: 'After'})").await;
    let (_f, rows) = pull_all(&mut b, "MATCH (p:Person) RETURN p.name AS name").await;
    assert_eq!(
        rows.len(),
        1,
        "the aborted tx must have staged nothing, got {rows:?}"
    );
    assert_eq!(rows[0].get("name"), Some(&Value::String("After".into())));

    goodbye(&mut b).await;
    a.shutdown().await.ok();
    b.shutdown().await.ok();
    task.abort();
}

/// Run a statement and return the metadata of its closing `SUCCESS`
/// (after a single PULL) — e.g. to inspect the write `stats` map.
async fn run_capture_close(stream: &mut TcpStream, cypher: &str) -> BTreeMap<String, Value> {
    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String(cypher.into()),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(stream, &pack(&run)).await;
    match recv_msg(stream).await {
        Response::Success(_) => {}
        other => panic!("expected head SUCCESS, got {other:?}"),
    }
    let pull = Value::Struct {
        tag: struct_tag::PULL,
        fields: vec![Value::Map({
            let mut m = BTreeMap::new();
            m.insert("n".into(), Value::Int(-1));
            m
        })],
    };
    send_msg(stream, &pack(&pull)).await;
    loop {
        match recv_msg(stream).await {
            Response::Record(_) => {}
            Response::Success(meta) => return meta,
            other => panic!("unexpected message capturing close: {other:?}"),
        }
    }
}

#[tokio::test]
async fn bolt_neo4j_type_introspection_and_counters() {
    // The Neo4j connection type fires db.*, apoc.meta.* and SHOW, uses
    // elementId(), and expects write counters in the closing SUCCESS.
    let (bolt_addr, task) = boot_bolt("bolt-neo4j", Duration::ZERO).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    // A write reports counters in the closing SUCCESS `stats` map.
    let close = run_capture_close(
        &mut stream,
        "CREATE (a:Person {name: 'Alice', age: 30})-[:KNOWS]->(b:Person {name: 'Bob'})",
    )
    .await;
    let stats = match close.get("stats") {
        Some(Value::Map(m)) => m,
        other => panic!("write summary has no stats map: {other:?}"),
    };
    assert_eq!(stats.get("nodes-created"), Some(&Value::Int(2)));
    assert_eq!(stats.get("relationships-created"), Some(&Value::Int(1)));

    pull_all(&mut stream, "CREATE (c:Company {name: 'NamiDB'})").await;
    pull_all(
        &mut stream,
        "MATCH (a:Person {name:'Alice'}),(c:Company {name:'NamiDB'}) \
         CREATE (a)-[:WORKS_AT {role: 'founder'}]->(c)",
    )
    .await;

    // db.labels()
    let (_f, rows) = pull_all(&mut stream, "CALL db.labels()").await;
    assert!(rows
        .iter()
        .any(|r| r.get("label") == Some(&Value::String("Person".into()))));

    // db.propertyKeys(): the same answer as the Cypher procedure (3.6.1),
    // every node property key, declared or not.
    let (fields, rows) = pull_all(&mut stream, "CALL db.propertyKeys()").await;
    assert_eq!(fields, vec!["propertyKey".to_string()]);
    for key in ["name", "age"] {
        assert!(
            rows.iter()
                .any(|r| r.get("propertyKey") == Some(&Value::String(key.into()))),
            "db.propertyKeys() lacks `{key}`: {rows:?}"
        );
    }

    // apoc.meta.nodeTypeProperties(): APOC shape, propertyTypes is a list.
    let (fields, rows) = pull_all(&mut stream, "CALL apoc.meta.nodeTypeProperties()").await;
    assert!(fields.iter().any(|f| f == "nodeLabels"));
    let person_name = rows
        .iter()
        .find(|r| {
            r.get("propertyName") == Some(&Value::String("name".into()))
                && matches!(
                    r.get("nodeLabels"),
                    Some(Value::List(l)) if l.contains(&Value::String("Person".into()))
                )
        })
        .expect("Person.name row present");
    assert!(
        matches!(person_name.get("propertyTypes"), Some(Value::List(_))),
        "apoc propertyTypes must be a list, got {:?}",
        person_name.get("propertyTypes")
    );

    // apoc.meta.relTypeProperties(): endpoint labels populated.
    let (_f, rows) = pull_all(&mut stream, "CALL apoc.meta.relTypeProperties()").await;
    let works = rows
        .iter()
        .find(|r| r.get("relType") == Some(&Value::String(":`WORKS_AT`".into())))
        .expect("WORKS_AT row present");
    assert!(matches!(
        works.get("sourceNodeLabels"),
        Some(Value::List(l)) if l.contains(&Value::String("Person".into()))
    ));
    assert!(matches!(
        works.get("targetNodeLabels"),
        Some(Value::List(l)) if l.contains(&Value::String("Company".into()))
    ));

    // SHOW DATABASES resolves the default database name.
    let (_f, rows) = pull_all(&mut stream, "SHOW DATABASES").await;
    assert!(rows
        .iter()
        .any(|r| r.get("name") == Some(&Value::String("neo4j".into()))));

    // elementId() returns a non-empty id string (G.V() uses it to fetch
    // and expand nodes/edges).
    let (_f, rows) = pull_all(
        &mut stream,
        "MATCH (n:Person {name:'Alice'}) RETURN elementId(n) AS eid",
    )
    .await;
    assert!(
        matches!(rows.first().and_then(|r| r.get("eid")), Some(Value::String(s)) if !s.is_empty()),
        "elementId(n) should be a non-empty string: {rows:?}"
    );

    goodbye(&mut stream).await;
    stream.shutdown().await.ok();
    task.abort();
}

/// Bolt guarantees `fields[i]` names `record[i]`. The field list is now
/// ordered by the RETURN clause rather than by a `BTreeMap`'s key order, so
/// this asserts the values moved with it — reading raw record positions
/// instead of re-keying by name, which is what hid the question until now.
#[tokio::test]
async fn bolt_fields_are_return_order_and_values_line_up_positionally() {
    let (bolt_addr, task) = boot_bolt("bolt-field-order", Duration::ZERO).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    // Deliberately anti-alphabetical: sorted order would be [a, b, c] and
    // would pair every value with the wrong name.
    let (fields, rows) = run_pull_positional(&mut stream, "RETURN 3 AS c, 1 AS a, 2 AS b").await;
    assert_eq!(
        fields,
        vec!["c".to_string(), "a".to_string(), "b".to_string()],
        "fields must follow the RETURN clause"
    );
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0],
        vec![Value::Int(3), Value::Int(1), Value::Int(2)],
        "record values must be in the same order as the fields that name them"
    );

    // The same property with ORDER BY / LIMIT above the projection, and with
    // values that make a desync unambiguous.
    let (fields, rows) = run_pull_positional(
        &mut stream,
        "UNWIND [10, 20] AS n RETURN n AS zulu, n * 100 AS alpha ORDER BY zulu DESC LIMIT 1",
    )
    .await;
    assert_eq!(fields, vec!["zulu".to_string(), "alpha".to_string()]);
    assert_eq!(rows[0], vec![Value::Int(20), Value::Int(2000)]);

    goodbye(&mut stream).await;
    task.abort();
}

/// A RESET (or GOODBYE) sent while a RUN is executing interrupts the
/// statement, as in Neo4j. Before, the session only looked at the queued
/// RESET once the statement had run to completion: a runaway read held the
/// connection (and its CPU) until it finished or timed out.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bolt_reset_interrupts_a_running_read() {
    // No query timeout and no row cap: only the RESET can stop the read.
    let (bolt_addr, task) = boot_bolt_config(
        "bolt-reset-interrupts",
        Duration::ZERO,
        Duration::ZERO,
        DEFAULT_POST_AUTH_MESSAGE_BYTES,
        0,
    )
    .await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;

    // CPU-bound for minutes with little memory.
    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String(
                "UNWIND range(1, 1000000) AS i \
                 RETURN sum(reduce(s = 0, x IN range(1, 5000) | s + x)) AS t"
                    .into(),
            ),
            Value::Map(BTreeMap::new()),
            Value::Map(BTreeMap::new()),
        ],
    };
    send_msg(&mut stream, &pack(&run)).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let reset = Value::Struct {
        tag: struct_tag::RESET,
        fields: vec![],
    };
    let sent = std::time::Instant::now();
    send_msg(&mut stream, &pack(&reset)).await;

    // The interrupted RUN fails, then the RESET succeeds.
    let answered = tokio::time::timeout(Duration::from_secs(10), async {
        let mut responses = Vec::new();
        loop {
            let response = recv_msg(&mut stream).await;
            let done = matches!(response, Response::Success(_));
            responses.push(response);
            if done {
                return responses;
            }
        }
    })
    .await
    .expect("RESET must interrupt the running statement");
    let latency = sent.elapsed();
    assert!(
        matches!(answered.first(), Some(Response::Failure(_))),
        "the interrupted RUN must fail: {answered:?}"
    );
    assert!(
        latency < Duration::from_secs(2),
        "RESET took {latency:?} to interrupt the statement"
    );

    // The session is READY again.
    let (_, rows) = run_pull(&mut stream, "RETURN 1 AS one").await;
    assert_eq!(rows.len(), 1);
    goodbye(&mut stream).await;
    task.abort();
}

// ─── 3.6 c-bolt: per-request timeouts over Bolt ──────────────────────────

/// Send RUN with `extra` and return its first answer.
async fn run_with_extra(
    stream: &mut TcpStream,
    cypher: &str,
    extra: BTreeMap<String, Value>,
) -> Response {
    let run = Value::Struct {
        tag: struct_tag::RUN,
        fields: vec![
            Value::String(cypher.into()),
            Value::Map(BTreeMap::new()),
            Value::Map(extra),
        ],
    };
    send_msg(stream, &pack(&run)).await;
    recv_msg(stream).await
}

fn tx_timeout_extra(ms: i64) -> BTreeMap<String, Value> {
    BTreeMap::from([("tx_timeout".to_string(), Value::Int(ms))])
}

async fn send_reset(stream: &mut TcpStream) {
    let reset = Value::Struct {
        tag: struct_tag::RESET,
        fields: vec![],
    };
    send_msg(stream, &pack(&reset)).await;
}

/// Read answers until a SUCCESS (the RESET's), returning them all.
async fn answers_until_success(stream: &mut TcpStream, within: Duration) -> Vec<Response> {
    tokio::time::timeout(within, async {
        let mut responses = Vec::new();
        loop {
            let response = recv_msg(stream).await;
            let done = matches!(response, Response::Success(_));
            responses.push(response);
            if done {
                return responses;
            }
        }
    })
    .await
    .expect("no SUCCESS in time")
}

fn failure_of(response: &Response) -> (String, String) {
    let Response::Failure(meta) = response else {
        panic!("expected FAILURE, got {response:?}");
    };
    let text = |key: &str| match meta.get(key) {
        Some(Value::String(s)) => s.clone(),
        _ => String::new(),
    };
    (text("code"), text("message"))
}

async fn count_label(stream: &mut TcpStream, label: &str) -> i64 {
    let (_, rows) = pull_all(stream, &format!("MATCH (n:{label}) RETURN count(n) AS c")).await;
    match rows[0].get("c") {
        Some(Value::Int(c)) => *c,
        other => panic!("count answered {other:?}"),
    }
}

/// An auto-commit RUN's `tx_timeout` lowers the server's write timeout, a
/// larger one is clamped to it (no `NAMIDB_WRITE_TIMEOUT_MAX` here), and the
/// timeout failure carries the limit, the elapsed time and the progress, as
/// the HTTP 504 does. Nothing is committed.
#[tokio::test]
async fn bolt_run_tx_timeout_lowers_the_write_timeout_and_is_clamped() {
    // Server read/write timeout 1.5 s.
    let (bolt_addr, task) = boot_bolt_full(
        "bolt-c-run-timeout",
        Duration::ZERO,
        Duration::from_millis(1500),
    )
    .await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;
    let endless = "UNWIND range(1, 50000000) AS i \
                   CREATE (:Doc {i: i, v: reduce(s = 0, x IN range(1, 200) | s + x)})";

    // Lowered to 200 ms.
    let started = std::time::Instant::now();
    let answer = run_with_extra(&mut stream, endless, tx_timeout_extra(200)).await;
    let took = started.elapsed();
    let (code, message) = failure_of(&answer);
    assert_eq!(code, "Neo.ClientError.Transaction.TransactionTimedOut");
    for part in ["(limit 200 ms)", "nothing was committed", "nodes created"] {
        assert!(message.contains(part), "{part:?} missing from {message:?}");
    }
    assert!(
        took < Duration::from_millis(1400),
        "the lowered timeout fired after {took:?}"
    );
    send_reset(&mut stream).await;
    answers_until_success(&mut stream, Duration::from_secs(5)).await;

    // An hour asked, the server's 1.5 s granted.
    let started = std::time::Instant::now();
    let answer = run_with_extra(&mut stream, endless, tx_timeout_extra(3_600_000)).await;
    let took = started.elapsed();
    let (code, message) = failure_of(&answer);
    assert_eq!(code, "Neo.ClientError.Transaction.TransactionTimedOut");
    assert!(message.contains("(limit 1500 ms)"), "{message:?}");
    assert!(
        took < Duration::from_secs(10),
        "the clamped timeout fired after {took:?}"
    );
    send_reset(&mut stream).await;
    answers_until_success(&mut stream, Duration::from_secs(5)).await;

    // A read RUN is bounded by its tx_timeout too.
    let answer = run_with_extra(
        &mut stream,
        "UNWIND range(1, 50000000) AS i RETURN sum(reduce(s = 0, x IN range(1, 200) | s + x)) AS t",
        tx_timeout_extra(200),
    )
    .await;
    assert_eq!(
        failure_of(&answer).0,
        "Neo.ClientError.Transaction.TransactionTimedOut"
    );
    send_reset(&mut stream).await;
    answers_until_success(&mut stream, Duration::from_secs(5)).await;

    assert_eq!(
        count_label(&mut stream, "Doc").await,
        0,
        "nothing was committed"
    );
    goodbye(&mut stream).await;
    task.abort();
}

/// A BEGIN `tx_timeout` bounds the whole transaction: an idle transaction
/// is rolled back at its deadline, releasing the writer to the next client
/// at once, and its COMMIT then fails with the timeout. No server timeouts
/// and no idle timeout are set, so only the client's budget can do this.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bolt_begin_tx_timeout_expires_the_transaction_and_releases_the_writer() {
    let (bolt_addr, task) = boot_bolt("bolt-c-begin-timeout", Duration::ZERO).await;
    let mut a = TcpStream::connect(bolt_addr).await.expect("connect a");
    handshake(&mut a).await;
    hello_and_logon(&mut a, "test-token").await;
    let begin = Value::Struct {
        tag: struct_tag::BEGIN,
        fields: vec![Value::Map(tx_timeout_extra(400))],
    };
    send_msg(&mut a, &pack(&begin)).await;
    assert!(matches!(recv_msg(&mut a).await, Response::Success(_)));
    pull_all(&mut a, "CREATE (:Person {name: 'Staged'})").await;

    // B's write waits for A's writer, and gets it when A's budget runs out.
    let mut b = TcpStream::connect(bolt_addr).await.expect("connect b");
    handshake(&mut b).await;
    hello_and_logon(&mut b, "test-token").await;
    let started = std::time::Instant::now();
    tokio::time::timeout(
        Duration::from_secs(5),
        pull_all(&mut b, "CREATE (:Person {name: 'After'})"),
    )
    .await
    .expect("the expired transaction kept the writer");
    let waited = started.elapsed();
    assert!(waited < Duration::from_secs(3), "B waited {waited:?}");

    // A's COMMIT is answered with the timeout (no unsolicited FAILURE came
    // before it), and nothing of A was committed.
    let commit_msg = Value::Struct {
        tag: struct_tag::COMMIT,
        fields: vec![],
    };
    send_msg(&mut a, &pack(&commit_msg)).await;
    let (code, message) = failure_of(&recv_msg(&mut a).await);
    assert_eq!(code, "Neo.ClientError.Transaction.TransactionTimedOut");
    assert!(message.contains("400 ms"), "{message:?}");
    send_reset(&mut a).await;
    assert!(matches!(recv_msg(&mut a).await, Response::Success(_)));
    let (_, rows) = pull_all(&mut a, "MATCH (p:Person) RETURN p.name AS name").await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].get("name"), Some(&Value::String("After".into())));

    // A statement inside a transaction runs under the transaction's
    // deadline, and its timeout reports progress.
    let begin = Value::Struct {
        tag: struct_tag::BEGIN,
        fields: vec![Value::Map(tx_timeout_extra(300))],
    };
    send_msg(&mut a, &pack(&begin)).await;
    assert!(matches!(recv_msg(&mut a).await, Response::Success(_)));
    let answer = run_with_extra(
        &mut a,
        "UNWIND range(1, 50000000) AS i \
         CREATE (:Doc {i: i, v: reduce(s = 0, x IN range(1, 200) | s + x)})",
        BTreeMap::new(),
    )
    .await;
    let (code, message) = failure_of(&answer);
    assert_eq!(code, "Neo.ClientError.Transaction.TransactionTimedOut");
    for part in [
        "(limit 300 ms)",
        "the transaction was rolled back",
        "nodes created",
    ] {
        assert!(message.contains(part), "{part:?} missing from {message:?}");
    }
    send_reset(&mut a).await;
    answers_until_success(&mut a, Duration::from_secs(5)).await;
    assert_eq!(count_label(&mut b, "Doc").await, 0);

    // Inside its budget a transaction commits normally.
    let begin = Value::Struct {
        tag: struct_tag::BEGIN,
        fields: vec![Value::Map(tx_timeout_extra(10_000))],
    };
    send_msg(&mut a, &pack(&begin)).await;
    assert!(matches!(recv_msg(&mut a).await, Response::Success(_)));
    pull_all(&mut a, "CREATE (:Person {name: 'InTime'})").await;
    commit(&mut a).await;
    assert_eq!(count_label(&mut b, "Person").await, 2);

    goodbye(&mut a).await;
    goodbye(&mut b).await;
    task.abort();
}

/// PCSB-2: a BEGIN asking for a `tx_timeout` above the server's write
/// timeout must not get a whole-transaction budget capped at that timeout.
/// 3.5.5 ignored the field, so each statement got the write timeout and a
/// transaction that runs longer than it in all (think time included)
/// committed; it still does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bolt_begin_tx_timeout_above_the_write_timeout_keeps_the_transaction_open() {
    // Server read/write timeout 600 ms, no idle limit.
    let (bolt_addr, task) = boot_bolt_full(
        "bolt-c-begin-long",
        Duration::ZERO,
        Duration::from_millis(600),
    )
    .await;
    let mut a = TcpStream::connect(bolt_addr).await.expect("connect a");
    handshake(&mut a).await;
    hello_and_logon(&mut a, "test-token").await;
    let begin = Value::Struct {
        tag: struct_tag::BEGIN,
        fields: vec![Value::Map(tx_timeout_extra(600_000))],
    };
    send_msg(&mut a, &pack(&begin)).await;
    assert!(matches!(recv_msg(&mut a).await, Response::Success(_)));
    for i in 0..3 {
        pull_all(&mut a, &format!("CREATE (:Person {{name: 'Long{i}'}})")).await;
        // Think time: the transaction outlives the per-statement timeout.
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    commit(&mut a).await;
    assert_eq!(count_label(&mut a, "Person").await, 3);
    goodbye(&mut a).await;
    task.abort();
}

/// A CPU-bound statement inside an explicit transaction no longer keeps the
/// connection from seeing a RESET: the statement stops at once, the
/// transaction is rolled back and the writer is free for the next client.
/// No timeouts are set, so only the RESET can stop it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bolt_reset_interrupts_a_running_in_tx_statement_and_frees_the_writer() {
    let (bolt_addr, task) = boot_bolt("bolt-c-tx-reset", Duration::ZERO).await;
    let mut a = TcpStream::connect(bolt_addr).await.expect("connect a");
    handshake(&mut a).await;
    hello_and_logon(&mut a, "test-token").await;
    let mut b = TcpStream::connect(bolt_addr).await.expect("connect b");
    handshake(&mut b).await;
    hello_and_logon(&mut b, "test-token").await;

    for statement in [
        // A write: every input row is a cooperative check.
        "UNWIND range(1, 1000000) AS i \
         CREATE (:Spin {v: reduce(s = 0, x IN range(1, 20000) | s + x)})",
        // A read against the transaction's overlay.
        "UNWIND range(1, 1000000) AS i \
         RETURN sum(reduce(s = 0, x IN range(1, 5000) | s + x)) AS t",
    ] {
        begin(&mut a).await;
        let run = Value::Struct {
            tag: struct_tag::RUN,
            fields: vec![
                Value::String(statement.into()),
                Value::Map(BTreeMap::new()),
                Value::Map(BTreeMap::new()),
            ],
        };
        send_msg(&mut a, &pack(&run)).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        let sent = std::time::Instant::now();
        send_reset(&mut a).await;
        let answers = answers_until_success(&mut a, Duration::from_secs(10)).await;
        let latency = sent.elapsed();
        assert!(
            matches!(answers.first(), Some(Response::Failure(_))),
            "{statement}: the interrupted RUN must fail: {answers:?}"
        );
        assert!(
            latency < Duration::from_secs(3),
            "{statement}: RESET took {latency:?}"
        );
        // The writer is free.
        tokio::time::timeout(Duration::from_secs(5), pull_all(&mut b, "CREATE (:Free)"))
            .await
            .expect("the reset transaction kept the writer");
    }
    assert_eq!(
        count_label(&mut b, "Spin").await,
        0,
        "nothing was committed"
    );
    assert_eq!(count_label(&mut b, "Free").await, 2);
    goodbye(&mut a).await;
    goodbye(&mut b).await;
    task.abort();
}

/// 3.8: a statement deeper than the parser's limit (8,192 chained `WITH`
/// clauses, `UNION` parts or nested `CALL` blocks; 3.7.0 overflowed its
/// stack and aborted the process from about 1,376) gets a syntax FAILURE on
/// Bolt, and the same connection keeps serving after RESET.
#[test]
fn bolt_too_deep_statements_fail_and_the_session_recovers() {
    // A test build's frames are far larger than a release server's.
    std::thread::Builder::new()
        .stack_size(1024 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .thread_stack_size(1024 * 1024 * 1024)
                .enable_all()
                .build()
                .expect("runtime")
                .block_on(too_deep_statements_on_bolt())
        })
        .expect("thread")
        .join()
        .expect("bolt deep statements");
}

async fn too_deep_statements_on_bolt() {
    let (bolt_addr, task) = boot_bolt("bolt-deep", Duration::from_secs(30)).await;
    let mut stream = TcpStream::connect(bolt_addr).await.expect("connect bolt");
    handshake(&mut stream).await;
    hello_and_logon(&mut stream, "test-token").await;
    let n = 8_192;
    let mut with = String::from("WITH 0 AS x0");
    for i in 1..n {
        with.push_str(&format!(" WITH x{} + 1 AS x{i}", i - 1));
    }
    with.push_str(&format!(" RETURN x{} AS x", n - 1));
    let union = vec!["RETURN 1 AS x"; n].join(" UNION ");
    let call = format!(
        "{}RETURN 1 AS x{} RETURN x",
        "CALL { ".repeat(n),
        " }".repeat(n)
    );
    for (shape, statement) in [("with", with), ("union", union), ("call", call)] {
        let run = Value::Struct {
            tag: struct_tag::RUN,
            fields: vec![
                Value::String(statement),
                Value::Map(BTreeMap::new()),
                Value::Map(BTreeMap::new()),
            ],
        };
        send_msg(&mut stream, &pack(&run)).await;
        let meta = match recv_msg(&mut stream).await {
            Response::Failure(meta) => meta,
            other => panic!("{shape}: a too-deep statement must fail, got {other:?}"),
        };
        assert_eq!(
            meta.get("code"),
            Some(&Value::String(
                "Neo.ClientError.Statement.SyntaxError".into()
            )),
            "{shape}: {meta:?}"
        );
        match meta.get("message") {
            Some(Value::String(message)) => {
                assert!(message.contains("too deep"), "{shape}: {message}")
            }
            other => panic!("{shape}: FAILURE missing message: {other:?}"),
        }
        let reset = Value::Struct {
            tag: struct_tag::RESET,
            fields: vec![],
        };
        send_msg(&mut stream, &pack(&reset)).await;
        match recv_msg(&mut stream).await {
            Response::Success(_) => {}
            other => panic!("{shape}: RESET should recover to READY, got {other:?}"),
        }
        let (_fields, rows) = pull_all(&mut stream, "RETURN 1 AS one").await;
        assert_eq!(rows.len(), 1, "{shape}: the session still serves");
    }
    stream.shutdown().await.ok();
    task.abort();
}

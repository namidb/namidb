//! 3.6 c-write (ab-11): an oversized `/v0/cypher` body gets a 413 the
//! client can read.
//!
//! The admission check refuses a body whose `Content-Length` is over the
//! limit before reading it. Answering at once and closing left the client
//! still writing into a closed socket: it saw a broken pipe or a reset and
//! never the 413. The body is now read and discarded first, bounded in
//! bytes and time (one frame at a time, nothing retained), and the 413 is
//! sent once the client has finished sending, or with `Connection: close`
//! when the bound stopped the drain.
//!
//! `NAMIDB_HTTP_OVERSIZE_DRAIN_BYTES` (default 64 MiB) bounds the drain; `0`
//! answers without reading (3.6.0-rc1). The time bound is
//! `NAMIDB_HTTP_OVERSIZE_DRAIN_MS` (default 10000).

use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use axum::body::{Body, HttpBody};
use axum::http::{header, HeaderValue};
use axum::response::Response;

static DRAINED: AtomicU64 = AtomicU64::new(0);

/// Oversized bodies drained before their 413.
pub(crate) fn drained() -> u64 {
    DRAINED.load(Ordering::Relaxed)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

fn drain_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| env_u64("NAMIDB_HTTP_OVERSIZE_DRAIN_BYTES", 64 << 20))
}

fn drain_time() -> Duration {
    static TIME: OnceLock<Duration> = OnceLock::new();
    *TIME.get_or_init(|| Duration::from_millis(env_u64("NAMIDB_HTTP_OVERSIZE_DRAIN_MS", 10_000)))
}

/// Read and discard `body`, at most `max_bytes` and for at most `max_time`.
/// `true` when the body ended within the bounds.
async fn drain(mut body: Body, max_bytes: u64, max_time: Duration) -> bool {
    let read = async {
        let mut seen: u64 = 0;
        loop {
            let frame =
                std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await;
            match frame {
                None => return true,
                Some(Err(_)) => return false,
                Some(Ok(frame)) => {
                    if let Some(data) = frame.data_ref() {
                        seen = seen.saturating_add(data.len() as u64);
                    }
                    if seen > max_bytes {
                        return false;
                    }
                }
            }
        }
    };
    tokio::time::timeout(max_time, read).await.unwrap_or(false)
}

/// Send `response` (a 413) for the oversized `request`: its body drained
/// first within the bounds, `Connection: close` when it was not drained to
/// its end. A client that waits for `100 Continue` has not sent the body:
/// it gets the 413 at once (reading the body would invite the upload).
pub(crate) async fn respond_after_drain(
    request: axum::extract::Request,
    mut response: Response,
) -> Response {
    let expects_continue = request
        .headers()
        .get(header::EXPECT)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("100-continue"));
    if expects_continue {
        response
            .headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("close"));
        return response;
    }
    respond_after_drain_body(request.into_body(), response).await
}

async fn respond_after_drain_body(body: Body, mut response: Response) -> Response {
    let max_bytes = drain_bytes();
    let complete = max_bytes > 0 && drain(body, max_bytes, drain_time()).await;
    if max_bytes > 0 {
        DRAINED.fetch_add(1, Ordering::Relaxed);
    }
    if !complete {
        response
            .headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("close"));
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunked(chunks: usize, size: usize) -> Body {
        Body::from_stream(futures::stream::iter((0..chunks).map(move |_| {
            Ok::<_, std::io::Error>(bytes::Bytes::from(vec![b'x'; size]))
        })))
    }

    /// ab-11 end to end: a client that sends a body over the limit reads a
    /// 413 over the same connection (it used to get a broken pipe).
    #[tokio::test]
    async fn an_oversized_body_gets_a_readable_413_over_tcp() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        if drain_bytes() == 0 {
            return;
        }
        let (store, paths) = namidb_storage::parse_uri("memory://c-write-oversize").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths).await.unwrap();
        let state = crate::AppState::new(writer, None, "c-write-oversize".into())
            .with_http_body_limit(64 * 1024);
        let app = crate::build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let body = vec![b' '; 4 << 20];
        let head = format!(
            "POST /v0/cypher HTTP/1.1\r\nhost: localhost\r\ncontent-type: application/json\r\n\
             content-length: {}\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes()).await.unwrap();
        stream
            .write_all(&body)
            .await
            .expect("the whole body is accepted, no broken pipe");
        let mut response = Vec::new();
        let mut chunk = [0u8; 4096];
        let read = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let n = stream.read(&mut chunk).await.unwrap();
                if n == 0 {
                    break;
                }
                response.extend_from_slice(&chunk[..n]);
                if String::from_utf8_lossy(&response).contains("NAMIDB_HTTP_MAX_BODY_BYTES") {
                    break;
                }
            }
        })
        .await;
        assert!(read.is_ok(), "no response");
        let text = String::from_utf8_lossy(&response);
        assert!(text.starts_with("HTTP/1.1 413"), "{text}");
        assert!(text.contains("NAMIDB_HTTP_MAX_BODY_BYTES"), "{text}");
        server.abort();
    }

    #[tokio::test]
    async fn drains_within_its_bounds_and_reports_a_partial_drain() {
        assert!(drain(chunked(16, 1 << 16), 2 << 20, Duration::from_secs(5)).await);
        assert!(!drain(chunked(64, 1 << 16), 1 << 20, Duration::from_secs(5)).await);
        let before = drained();
        let response = respond_after_drain_body(
            chunked(4, 1024),
            Response::builder()
                .status(413)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(response.status(), 413);
        assert!(response.headers().get(header::CONNECTION).is_none());
        assert_eq!(drained(), before + 1);

        // `Expect: 100-continue`: answered without reading the body.
        let request = axum::http::Request::builder()
            .header(header::EXPECT, "100-continue")
            .body(chunked(64, 1 << 16))
            .unwrap();
        let response = respond_after_drain(
            request,
            Response::builder()
                .status(413)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(response.headers()[header::CONNECTION], "close");
    }
}

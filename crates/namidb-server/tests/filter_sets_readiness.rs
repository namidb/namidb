//! 3.8 (S8 with W8, review rW89-3): `/v0/health?ready=warm` waits for the
//! open-time filter membership partitions (the `filter_sets` warm-up
//! phase), bounded by `NAMIDB_WARM_FILTER_SETS_MAX_WAIT`.
//!
//! A namespace with a vector index and two native filter properties is
//! served with every partition build slowed to 1.5 s (test hook): while
//! they build, `?ready=warm` answers 503 `warming` with the phase running;
//! once both are built it answers 200, the phase reports them, and the first
//! filtered membership needs no build.
//!
//! Process-wide knobs (the filter build hooks): one test in this file.

#![cfg(feature = "vector-index")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const LABEL: &str = "Doc";
const DIM: usize = 8;
const BUILD_DELAY_MS: u64 = 1_500;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![
                PropertyDef::new("embedding", DataType::FloatVector { dim: DIM as u32 }, true)
                    .unwrap(),
                PropertyDef::new("parentId", DataType::Utf8, true)
                    .unwrap()
                    .with_indexed(true),
                PropertyDef::new("flag", DataType::Bool, true)
                    .unwrap()
                    .with_indexed(true),
            ],
        })
        .unwrap()
        .build()
}

async fn serve(state: namidb_server::AppState) -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = namidb_server::build_router(state);
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

async fn health(addr: std::net::SocketAddr) -> (u16, serde_json::Value) {
    let response = reqwest::Client::new()
        .get(format!("http://{addr}/v0/health?ready=warm"))
        .send()
        .await
        .unwrap();
    let status = response.status().as_u16();
    (
        status,
        serde_json::from_str(&response.text().await.unwrap()).unwrap(),
    )
}

fn phase<'a>(warm: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    warm["phases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|phase| phase["name"] == name)
        .unwrap_or_else(|| panic!("no phase {name} in {warm}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ready_warm_waits_for_the_open_time_filter_partitions() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("w8-filter-sets").unwrap());
    {
        let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
            .await
            .unwrap();
        writer
            .register_vector_index(
                VectorIndexDescriptor {
                    name: "doc_emb".into(),
                    label: LABEL.into(),
                    property: "embedding".into(),
                    dim: DIM as u32,
                    metric: VectorMetric::Cosine,
                    r: 16,
                    l_build: 32,
                    alpha: 1.2,
                    quantization: VectorQuantization::None,
                },
                false,
            )
            .await
            .unwrap();
        for i in 0..2_000u32 {
            let mut properties = BTreeMap::new();
            properties.insert("parentId".into(), CoreValue::Str(format!("p{}", i % 20)));
            properties.insert("flag".into(), CoreValue::Bool(i % 3 == 0));
            properties.insert(
                "embedding".into(),
                CoreValue::Vec(
                    (0..DIM)
                        .map(|a| ((i as usize * 7 + a) % 13) as f32 + 0.5)
                        .collect(),
                ),
            );
            writer
                .upsert_node(
                    LABEL,
                    NodeId::new(),
                    &NodeWriteRecord {
                        properties,
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
        writer.compact_l0(&schema()).await.unwrap();
    }
    // A restart: a new writer, nothing built in this process yet for it.
    let writer = WriterSession::open(store, paths).await.unwrap();
    namidb_query::set_filter_membership_builds_for_tests(Some(true), None, BUILD_DELAY_MS);
    let built_before = namidb_query::filter_membership_builds().partitions_built;
    let started = Instant::now();
    let state = namidb_server::AppState::new(writer, None, "w8-filter-sets".into())
        .with_warm_up_for_tests(true, Duration::from_secs(60));
    let addr = serve(state).await;

    let mut saw_running = false;
    let ready = loop {
        let (status, body) = health(addr).await;
        match status {
            200 => break body,
            503 => {
                assert_eq!(body["code"], "warming", "{body}");
                if phase(&body["warm"], "filter_sets")["state"] == "running" {
                    saw_running = true;
                }
            }
            other => panic!("unexpected status {other}: {body}"),
        }
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "not ready in time: {body}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    let elapsed = started.elapsed();
    namidb_query::set_filter_membership_builds_for_tests(None, None, 0);
    eprintln!("ready after {elapsed:?}: {}", ready["warm"]);
    assert!(saw_running, "503 while the partitions were building");
    assert_eq!(ready["warm"]["state"], "warm", "{ready}");
    let filter_sets = phase(&ready["warm"], "filter_sets");
    assert_eq!(filter_sets["state"], "done", "{filter_sets}");
    assert_eq!(filter_sets["before_ready"], true, "{filter_sets}");
    assert_eq!(
        filter_sets["items"], 2,
        "both partitions built: {filter_sets}"
    );
    assert!(
        elapsed >= Duration::from_millis(2 * BUILD_DELAY_MS),
        "ready only after both slowed partition builds: {elapsed:?}"
    );
    assert_eq!(
        namidb_query::filter_membership_builds().partitions_built - built_before,
        2
    );
}

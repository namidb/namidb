//! 3.8 W1 (ingest-stall fix 7): a malformed `NAMIDB_SEARCH_LSM_*` value no
//! longer stops the Nodes and edge merges.
//!
//! In 3.7 every compaction pass parsed the search policy first and failed on
//! a bad value, so L0 only grew and, at the hard bound, every write waited
//! for good. Now `validate_search_lsm_env` names the variable (the server
//! refuses to start with it), and a full pass that still meets it merges the
//! node buckets and skips only the search consolidations.
//!
//! Single-test binary: it sets a process-wide variable.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value as CoreValue;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn doc(value: &str) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("v".to_string(), CoreValue::Str(value.to_string()));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_malformed_search_setting_is_named_and_does_not_stop_node_merges() {
    std::env::set_var("NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS", "0");
    std::env::set_var("NAMIDB_SEARCH_LSM_MAX_SEGMENT", "8");
    let error = namidb_storage::validate_search_lsm_env().unwrap_err();
    assert!(
        error
            .to_string()
            .contains("NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS"),
        "{error}"
    );

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("w1-env").unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let mut ids = Vec::new();
    for round in 0..3 {
        let id = NodeId::new();
        ids.push(id);
        writer
            .upsert_node("Doc", id, &doc(&format!("v{round}")))
            .unwrap();
        writer.commit_batch().await.unwrap();
        writer.flush(Schema::default()).await.unwrap();
    }
    assert_eq!(writer.max_l0_bucket_len(), 3);
    let outcome = writer
        .compact_l0(&Schema::default())
        .await
        .expect("the node merge runs despite the malformed search setting");
    assert!(outcome.source_ssts_removed >= 3, "{outcome:?}");
    assert!(writer.max_l0_bucket_len() < 3);
    for (round, id) in ids.iter().enumerate() {
        let node = writer
            .snapshot()
            .lookup_node_by_id(*id)
            .await
            .unwrap()
            .expect("every node survives the merge");
        assert_eq!(
            node.properties.get("v"),
            Some(&CoreValue::Str(format!("v{round}")))
        );
    }

    // A valid value validates; the unknown name is reported for a warning.
    std::env::set_var("NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS", "65536");
    assert_eq!(
        namidb_storage::validate_search_lsm_env().unwrap(),
        vec!["NAMIDB_SEARCH_LSM_MAX_SEGMENT".to_string()]
    );
    std::env::remove_var("NAMIDB_SEARCH_LSM_MAX_SEGMENT");
    std::env::remove_var("NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS");
    assert!(namidb_storage::validate_search_lsm_env()
        .unwrap()
        .is_empty());
}

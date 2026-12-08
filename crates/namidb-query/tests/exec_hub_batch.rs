//! 3.7: a hop over many seeds whose edge type holds a hub reads the seeds'
//! partner lists in bounded batches instead of one seed at a time, and
//! relationship properties come from decoded pages kept in memory. Both
//! change how the rows are read, never which rows: every query here runs
//! with the batches and the page cache on and off, over flushed files,
//! later updates and deletions, and unflushed writes, and the rows must be
//! identical.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::walker::{hub_batch_windows, set_hub_batch_for_tests};
use namidb_query::{execute, lower, optimize, parse, Params, StatsCatalog};
use namidb_storage::edge_property_pages::set_edge_property_page_cache_for_tests;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const HUB_FORUMS: usize = 1_300;
const PEOPLE: usize = 300;

fn node(id: i64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("id".to_string(), CoreValue::I64(id));
    NodeWriteRecord {
        properties,
        schema_version: 0,
        ..Default::default()
    }
}

fn member(join: i64, role: Option<&str>) -> EdgeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("joinDate".to_string(), CoreValue::I64(join));
    if let Some(role) = role {
        properties.insert("role".to_string(), CoreValue::Str(role.to_string()));
    }
    EdgeWriteRecord {
        properties,
        schema_version: 0,
    }
}

async fn fixture() -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("hub-batch").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let forums: Vec<NodeId> = (0..HUB_FORUMS).map(|_| NodeId::new()).collect();
    let people: Vec<NodeId> = (0..=PEOPLE).map(|_| NodeId::new()).collect();
    for (i, id) in forums.iter().enumerate() {
        w.upsert_node("Forum", *id, &node(10_000 + i as i64))
            .unwrap();
    }
    for (i, id) in people.iter().enumerate() {
        w.upsert_node("Person", *id, &node(i as i64)).unwrap();
    }
    // Person 0 is a member of every forum: the hub of the inverse type.
    for (i, forum) in forums.iter().enumerate() {
        w.upsert_edge("HAS_MEMBER", *forum, people[0], &member(i as i64, None))
            .unwrap();
    }
    for i in 1..=PEOPLE {
        for k in 0..(i % 6) {
            let forum = forums[(i * 7 + k * 31) % HUB_FORUMS];
            let role = (k % 2 == 1).then_some("mod");
            w.upsert_edge(
                "HAS_MEMBER",
                forum,
                people[i],
                &member((i * 10 + k) as i64, role),
            )
            .unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    let schema = w.schema().clone();
    w.flush(schema).await.unwrap();
    // A second file: updates and deletions that win over the first.
    for i in (1..=PEOPLE).step_by(4) {
        let forum = forums[(i * 7) % HUB_FORUMS];
        if i % 8 == 1 {
            w.tombstone_edge("HAS_MEMBER", forum, people[i]).unwrap();
        } else {
            w.upsert_edge("HAS_MEMBER", forum, people[i], &member(-1, Some("upd")))
                .unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    let schema = w.schema().clone();
    w.flush(schema).await.unwrap();
    // Unflushed writes on top.
    w.upsert_edge(
        "HAS_MEMBER",
        forums[3],
        people[5],
        &member(77, Some("late")),
    )
    .unwrap();
    w.tombstone_edge("HAS_MEMBER", forums[0], people[0])
        .unwrap();
    w.commit_batch().await.unwrap();
    w
}

async fn rows(w: &WriterSession, q: &str) -> Vec<String> {
    let snapshot = w.snapshot();
    let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &StatsCatalog::empty());
    let mut out: Vec<String> = execute(&plan, &snapshot, &Params::new())
        .await
        .unwrap()
        .into_iter()
        .map(|row| format!("{:?}", row.bindings))
        .collect();
    out.sort();
    out
}

#[tokio::test]
async fn hub_batches_and_decoded_pages_return_the_same_rows() {
    let w = fixture().await;
    let queries = [
        "MATCH (p:Person) WITH p MATCH (p)<-[m:HAS_MEMBER]-(f:Forum) \
         WHERE m.joinDate > 5 RETURN p.id, f.id, m.joinDate, m.role",
        "MATCH (p:Person) WITH p MATCH (p)<-[m:HAS_MEMBER]-(f) \
         RETURN p.id, count(f) AS n, max(m.joinDate) AS last, collect(m.role) AS roles",
        "MATCH (p:Person) WITH p MATCH (p)<-[m:HAS_MEMBER]-(f) RETURN p.id, m",
        "MATCH (p:Person) WHERE p.id < 50 WITH p MATCH (p)<-[:HAS_MEMBER]-(f) \
         RETURN p.id, f.id",
    ];
    for q in queries {
        set_hub_batch_for_tests(Some(false));
        set_edge_property_page_cache_for_tests(Some(false));
        let old = rows(&w, q).await;
        set_hub_batch_for_tests(Some(true));
        set_edge_property_page_cache_for_tests(None);
        let before = hub_batch_windows();
        let new = rows(&w, q).await;
        let batched = hub_batch_windows() > before;
        let again = rows(&w, q).await;
        set_hub_batch_for_tests(None);
        assert!(!old.is_empty(), "{q}");
        assert_eq!(old, new, "{q}");
        assert_eq!(old, again, "{q}");
        if q.contains("m.joinDate > 5") {
            assert!(batched, "the hub window must be read in batches: {q}");
        }
    }
}

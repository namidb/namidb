//! Durable, resumable full-text base builds (3.6): a build that stops after
//! a checkpoint — the process died, the writer was replaced — continues from
//! that checkpoint against the basis it started from, and installs an index
//! that answers exactly like a build that never stopped. A job the index no
//! longer matches (dropped, re-created, a newer writer, a crash loop) is not
//! resumed, and the janitor reclaims what it leaves.
#![cfg(feature = "text-index")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use futures::TryStreamExt;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::search_build::{self, BuildCheckpointConfig, BuildKind};
use namidb_storage::search_lsm::{SearchLsmKind, SearchLsmStatus};
use namidb_storage::text::{parse_query_with, TextAnalyzer};
use namidb_storage::{Error, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use uuid::Uuid;

const WORDS: &[&str] = &[
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
];
const QUERIES: &[&str] = &[
    "alpha",
    "delta echo",
    "kilo",
    "romeo",
    "common",
    "papa quebec",
];

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                PropertyDef::new("title", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

fn text(ordinal: u64) -> String {
    let words = 2 + ordinal % 6;
    let mut out = vec!["common".to_string()];
    for slot in 0..words {
        out.push(WORDS[((ordinal * 7 + slot * 5) % WORDS.len() as u64) as usize].to_string());
    }
    out.push(format!("n{ordinal}"));
    out.join(" ")
}

fn doc(ordinal: u64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("body".into(), CoreValue::Str(text(ordinal)));
    properties.insert("title".into(), CoreValue::Str(text(ordinal + 1000)));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn id(ordinal: u64) -> NodeId {
    NodeId::from_uuid(Uuid::from_u128(
        0x0190_0000_0000_7000_8000_0000_0000_0000 + u128::from(ordinal),
    ))
}

fn checkpoints(every_ids: u64, stop_after: Option<u32>) -> BuildCheckpointConfig {
    BuildCheckpointConfig {
        interval: Duration::from_secs(3600),
        bytes: u64::MAX,
        ttl: Duration::from_secs(3600),
        max_resumes: 3,
        remote_runs: true,
        min_member_bytes: 0,
        every_ids: Some(every_ids),
        stop_after,
    }
}

struct Namespace {
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
    name: String,
}

impl Namespace {
    fn new(name: &str) -> Self {
        Self {
            store: Arc::new(InMemory::new()),
            paths: NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
            name: name.into(),
        }
    }

    async fn open(&self) -> WriterSession {
        WriterSession::open(self.store.clone(), self.paths.clone())
            .await
            .unwrap()
    }

    fn checkpoint(&self, config: Option<BuildCheckpointConfig>) {
        search_build::set_config_override(&self.name, config);
    }

    async fn jobs(&self) -> Vec<String> {
        search_build::list_jobs(self.store.as_ref(), &self.paths)
            .await
            .unwrap()
    }

    async fn objects(&self, prefix: Path) -> Vec<Path> {
        self.store
            .list(Some(&prefix))
            .map_ok(|meta| meta.location)
            .try_collect()
            .await
            .unwrap()
    }

    async fn build_leases(&self) -> Vec<Path> {
        self.objects(self.paths.pins_dir())
            .await
            .into_iter()
            .filter(|path| {
                path.filename()
                    .is_some_and(|name| name.starts_with(namidb_storage::paths::BUILD_PIN_PREFIX))
            })
            .collect()
    }

    async fn sweep(&self, writer: &WriterSession) -> namidb_storage::JanitorReport {
        namidb_storage::sweep_orphans_with(
            writer.manifest_store(),
            namidb_storage::SweepOptions::new(
                writer.current_manifest().version,
                Duration::ZERO,
                6,
                true,
            ),
        )
        .await
        .unwrap()
    }

    /// Wait for the background deletion of installed jobs.
    async fn wait_no_jobs(&self) {
        for _ in 0..200 {
            if self.jobs().await.is_empty() && self.build_leases().await.is_empty() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!(
            "installed build jobs were not deleted: {:?}",
            self.jobs().await
        );
    }
}

/// Every hit of `QUERIES` on `index`, as `(query, id, score)`.
async fn hits(
    writer: &WriterSession,
    index: &str,
    analyzer: TextAnalyzer,
) -> Vec<(String, NodeId, String)> {
    let mut out = Vec::new();
    for query in QUERIES {
        let found = writer
            .snapshot()
            .text_search(
                index,
                "Doc",
                &parse_query_with(analyzer, query),
                Some(10_000),
            )
            .await
            .unwrap()
            .unwrap_or_else(|| panic!("{index} serves natively"));
        for (id, score) in found {
            out.push(((*query).to_string(), id, format!("{score:.9}")));
        }
    }
    out.sort();
    out
}

fn status(writer: &WriterSession, index: &str) -> Option<SearchLsmStatus> {
    writer
        .current_manifest()
        .search_lsm
        .iter()
        .find(|state| state.kind == SearchLsmKind::Text && state.index_name == index)
        .map(|state| state.status)
}

/// `docs` documents under deterministic ids, flushed in batches and merged,
/// with an Active `body_ft`.
async fn corpus(namespace: &Namespace, docs: u64, legacy: bool) -> WriterSession {
    let mut writer = namespace.open().await;
    let descriptor = TextIndexDescriptor::new("body_ft".into(), "Doc".into(), vec!["body".into()]);
    let descriptor = if legacy {
        TextIndexDescriptor {
            analyzer: None,
            ..descriptor
        }
    } else {
        descriptor
    };
    writer.register_text_index(descriptor, false).await.unwrap();
    for ordinal in 0..docs {
        writer
            .upsert_node("Doc", id(ordinal), &doc(ordinal))
            .unwrap();
        if ordinal % 100 == 99 {
            writer.commit_batch().await.unwrap();
            writer.flush(schema()).await.unwrap();
        }
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    assert_eq!(status(&writer, "body_ft"), Some(SearchLsmStatus::Active));
    writer
}

/// The same writes after the stop, in both namespaces under comparison.
async fn writes_during_the_stop(writer: &mut WriterSession, docs: u64) {
    writer
        .upsert_node("Doc", id(docs + 1), &doc(docs + 1))
        .unwrap();
    writer.upsert_node("Doc", id(3), &doc(docs + 2)).unwrap();
    writer.tombstone_node("Doc", id(5)).unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
}

/// Nodes and edges only: leaves every search generation as it is, so a
/// stopped job still applies, while the node data its basis read is
/// superseded (only the build lease keeps it).
async fn compact_nodes(writer: &mut WriterSession) {
    let prepared = writer
        .compaction_basis()
        .prepare_without_search(&schema())
        .await
        .unwrap();
    writer.install_prepared_compaction(prepared).await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stopped_reanalysis_resumes_after_a_reopen_and_matches_a_fresh_one() {
    const DOCS: u64 = 600;
    let resumed_ns = Namespace::new("t2-reanalysis-resumed");
    let fresh_ns = Namespace::new("t2-reanalysis-fresh");
    fresh_ns.checkpoint(None);
    let before = search_build::counters(BuildKind::TextReanalysis);

    // Uninterrupted reference.
    let mut fresh = corpus(&fresh_ns, DOCS, true).await;
    let mut prepared = fresh
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await
        .unwrap()
        .expect("legacy index is a candidate");
    writes_during_the_stop(&mut fresh, DOCS).await;
    compact_nodes(&mut fresh).await;
    fresh
        .compaction_basis()
        .catch_up_text_reanalysis(&mut prepared)
        .await
        .unwrap();
    fresh.install_text_reanalysis(prepared).await.unwrap();
    let expected = hits(&fresh, "body_ft", TextAnalyzer::Folded).await;
    assert!(!expected.is_empty());

    // Stopped after its second checkpoint.
    let mut writer = corpus(&resumed_ns, DOCS, true).await;
    resumed_ns.checkpoint(Some(checkpoints(60, Some(2))));
    let stopped = writer
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await;
    assert!(matches!(stopped, Err(Error::Cancelled)), "{stopped:?}");
    let jobs = resumed_ns.jobs().await;
    assert_eq!(jobs.len(), 1, "one durable job");
    let checkpoint =
        search_build::latest_checkpoint(resumed_ns.store.as_ref(), &resumed_ns.paths, &jobs[0])
            .await
            .unwrap()
            .expect("checkpoint");
    assert_eq!(checkpoint.kind, BuildKind::TextReanalysis);
    assert!(checkpoint.rows_scanned > 0 && checkpoint.rows_scanned < DOCS);
    assert!(!checkpoint.runs.is_empty() || !checkpoint.docs.is_empty());
    assert_eq!(resumed_ns.build_leases().await.len(), 1);

    // Writes land, node data is merged away, a sweep runs: the lease keeps
    // the basis, and the sweep keeps the job.
    writes_during_the_stop(&mut writer, DOCS).await;
    compact_nodes(&mut writer).await;
    let report = resumed_ns.sweep(&writer).await;
    assert_eq!(report.build_jobs_live, 1, "{report:?}");
    assert!(report.build_objects > 0, "{report:?}");
    assert!(report.build_basis_retained > 0, "{report:?}");
    assert!(report.build_basis_retained_bytes > 0, "{report:?}");
    assert_eq!(resumed_ns.jobs().await, jobs);

    // The process goes away; a new writer resumes the job.
    drop(writer);
    let mut writer = resumed_ns.open().await;
    resumed_ns.checkpoint(Some(checkpoints(60, None)));
    let mut prepared = writer
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await
        .unwrap()
        .expect("still a candidate");
    assert!(prepared.resumed(), "the rebuild continued its checkpoint");
    assert_eq!(prepared.base_version(), checkpoint.basis_version);
    writer
        .compaction_basis()
        .catch_up_text_reanalysis(&mut prepared)
        .await
        .unwrap();
    writer.install_text_reanalysis(prepared).await.unwrap();
    assert_eq!(
        hits(&writer, "body_ft", TextAnalyzer::Folded).await,
        expected
    );

    let after = search_build::counters(BuildKind::TextReanalysis);
    assert!(after.resumed > before.resumed);
    assert!(after.checkpoints_written >= before.checkpoints_written + 2);
    assert!(after.completed > before.completed);
    resumed_ns.wait_no_jobs().await;
    let report = resumed_ns.sweep(&writer).await;
    assert_eq!(report.build_objects, 0, "{report:?}");
    resumed_ns.checkpoint(None);
}

/// 3.8: the rebuild an `ALTER FULLTEXT INDEX` asks for checkpoints and
/// resumes like the legacy migration: the requested analyzer is in the
/// manifest (`pending_analyzer`), so a new process continues the job toward
/// it, and the result answers like an uninterrupted rebuild.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stopped_alter_rebuild_resumes_after_a_reopen_and_matches_a_fresh_one() {
    const DOCS: u64 = 600;
    let english = TextAnalyzer::English;
    let resumed_ns = Namespace::new("t2-alter-resumed");
    let fresh_ns = Namespace::new("t2-alter-fresh");
    fresh_ns.checkpoint(None);
    let before = search_build::counters(BuildKind::TextReanalysis);

    // Uninterrupted reference.
    let mut fresh = corpus(&fresh_ns, DOCS, false).await;
    fresh
        .alter_text_index_analyzer("body_ft", english)
        .await
        .unwrap();
    let mut prepared = fresh
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await
        .unwrap()
        .expect("a pending ALTER is a candidate");
    writes_during_the_stop(&mut fresh, DOCS).await;
    fresh
        .compaction_basis()
        .catch_up_text_reanalysis(&mut prepared)
        .await
        .unwrap();
    fresh.install_text_reanalysis(prepared).await.unwrap();
    let expected = hits(&fresh, "body_ft", english).await;
    assert!(!expected.is_empty());

    // Stopped after its second checkpoint.
    let mut writer = corpus(&resumed_ns, DOCS, false).await;
    writer
        .alter_text_index_analyzer("body_ft", english)
        .await
        .unwrap();
    resumed_ns.checkpoint(Some(checkpoints(60, Some(2))));
    let stopped = writer
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await;
    assert!(matches!(stopped, Err(Error::Cancelled)), "{stopped:?}");
    let jobs = resumed_ns.jobs().await;
    assert_eq!(jobs.len(), 1, "one durable job");
    writes_during_the_stop(&mut writer, DOCS).await;

    // The process goes away; a new writer finds the pending analyzer in the
    // manifest and resumes the job toward it.
    drop(writer);
    let mut writer = resumed_ns.open().await;
    let pending = writer
        .current_manifest()
        .text_indexes
        .iter()
        .find(|descriptor| descriptor.name == "body_ft")
        .unwrap()
        .pending_analyzer;
    assert_eq!(pending, Some(english));
    resumed_ns.checkpoint(Some(checkpoints(60, None)));
    let mut prepared = writer
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await
        .unwrap()
        .expect("still a candidate");
    assert!(prepared.resumed(), "the rebuild continued its checkpoint");
    assert_eq!(prepared.target(), english);
    writer
        .compaction_basis()
        .catch_up_text_reanalysis(&mut prepared)
        .await
        .unwrap();
    writer.install_text_reanalysis(prepared).await.unwrap();
    assert_eq!(hits(&writer, "body_ft", english).await, expected);
    let after = search_build::counters(BuildKind::TextReanalysis);
    assert!(after.resumed > before.resumed);
    resumed_ns.wait_no_jobs().await;
    resumed_ns.checkpoint(None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stopped_base_build_resumes_and_activates_like_an_uninterrupted_one() {
    const DOCS: u64 = 500;
    let resumed_ns = Namespace::new("t2-base-resumed");
    let fresh_ns = Namespace::new("t2-base-fresh");
    let before = search_build::counters(BuildKind::TextBase);
    let title = || TextIndexDescriptor::new("title_ft".into(), "Doc".into(), vec!["title".into()]);

    let mut fresh = corpus(&fresh_ns, DOCS, false).await;
    fresh.register_text_index(title(), false).await.unwrap();
    fresh.flush(schema()).await.unwrap();
    assert_eq!(status(&fresh, "title_ft"), Some(SearchLsmStatus::Building));
    let prepared = fresh
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    writes_during_the_stop(&mut fresh, DOCS).await;
    fresh.install_prepared_compaction(prepared).await.unwrap();
    assert_eq!(status(&fresh, "title_ft"), Some(SearchLsmStatus::Active));
    let expected = hits(&fresh, "title_ft", TextAnalyzer::Folded).await;

    let mut writer = corpus(&resumed_ns, DOCS, false).await;
    writer.register_text_index(title(), false).await.unwrap();
    writer.flush(schema()).await.unwrap();
    resumed_ns.checkpoint(Some(checkpoints(40, Some(3))));
    let stopped = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await;
    assert!(matches!(stopped, Err(Error::Cancelled)), "{stopped:?}");
    assert_eq!(resumed_ns.jobs().await.len(), 1);
    writes_during_the_stop(&mut writer, DOCS).await;
    drop(writer);

    let mut writer = resumed_ns.open().await;
    resumed_ns.checkpoint(Some(checkpoints(40, None)));
    let prepared = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    writer.install_prepared_compaction(prepared).await.unwrap();
    assert_eq!(status(&writer, "title_ft"), Some(SearchLsmStatus::Active));
    assert_eq!(
        hits(&writer, "title_ft", TextAnalyzer::Folded).await,
        expected
    );
    let after = search_build::counters(BuildKind::TextBase);
    assert!(after.resumed > before.resumed);
    resumed_ns.wait_no_jobs().await;
    resumed_ns.checkpoint(None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_and_recreating_the_index_abandons_its_job_to_the_janitor() {
    let ns = Namespace::new("t2-ddl");
    let title = || TextIndexDescriptor::new("title_ft".into(), "Doc".into(), vec!["title".into()]);
    let mut writer = corpus(&ns, 300, false).await;
    writer.register_text_index(title(), false).await.unwrap();
    writer.flush(schema()).await.unwrap();
    ns.checkpoint(Some(checkpoints(40, Some(1))));
    assert!(matches!(
        writer
            .compaction_basis()
            .prepare_search_bases(&schema())
            .await,
        Err(Error::Cancelled)
    ));
    let stale = ns.jobs().await;
    assert_eq!(stale.len(), 1);

    writer.drop_text_index("title_ft", false).await.unwrap();
    writer.register_text_index(title(), false).await.unwrap();
    writer.flush(schema()).await.unwrap();
    // A stray object inside the dead job (a chunk whose checkpoint never
    // landed).
    ns.store
        .put(
            &ns.paths.build_chunk(&stale[0], "0190aaaa.run"),
            PutPayload::from_static(b"x"),
        )
        .await
        .unwrap();

    // The new generation builds from scratch (its key differs).
    ns.checkpoint(Some(checkpoints(40, None)));
    let before = search_build::counters(BuildKind::TextBase);
    let prepared = writer
        .compaction_basis()
        .prepare_search_bases(&schema())
        .await
        .unwrap();
    writer.install_prepared_compaction(prepared).await.unwrap();
    assert_eq!(status(&writer, "title_ft"), Some(SearchLsmStatus::Active));
    let after = search_build::counters(BuildKind::TextBase);
    assert_eq!(after.resumed, before.resumed, "the dead job is not resumed");

    // The new job is deleted on install; the dead one is the janitor's.
    for _ in 0..200 {
        if ns.jobs().await == stale {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(ns.jobs().await, stale);
    let report = ns.sweep(&writer).await;
    assert_eq!(report.build_jobs_live, 0, "{report:?}");
    assert!(report.build_objects_reclaimed >= 3, "{report:?}");
    assert!(ns.jobs().await.is_empty());
    assert!(
        ns.build_leases().await.is_empty(),
        "the dead lease is released"
    );
    ns.checkpoint(None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_job_claimed_by_a_newer_writer_is_refused_to_the_older_one() {
    let ns = Namespace::new("t2-fence");
    let old = corpus(&ns, 300, true).await;
    ns.checkpoint(Some(checkpoints(40, Some(1))));
    assert!(matches!(
        old.compaction_basis()
            .prepare_text_reanalysis("body_ft")
            .await,
        Err(Error::Cancelled)
    ));
    let old_basis = old.compaction_basis();

    // A newer writer takes the namespace over and claims the job (it stops
    // again right after the claim).
    let newer = ns.open().await;
    ns.checkpoint(Some(checkpoints(40, Some(0))));
    assert!(matches!(
        newer
            .compaction_basis()
            .prepare_text_reanalysis("body_ft")
            .await,
        Err(Error::Cancelled)
    ));
    let job = ns.jobs().await.remove(0);
    let claimed = search_build::latest_checkpoint(ns.store.as_ref(), &ns.paths, &job)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(claimed.attempts, 1);

    // The fenced writer may not continue it.
    ns.checkpoint(Some(checkpoints(40, None)));
    let refused = old_basis.prepare_text_reanalysis("body_ft").await;
    assert!(
        matches!(refused, Err(Error::Precondition(_))),
        "{refused:?}"
    );
    assert_eq!(ns.jobs().await, vec![job.clone()], "the job survives");

    // The newer writer finishes it.
    let mut newer = newer;
    let prepared = newer
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await
        .unwrap()
        .unwrap();
    assert!(prepared.resumed());
    newer.install_text_reanalysis(prepared).await.unwrap();
    drop(old);
    ns.wait_no_jobs().await;
    ns.checkpoint(None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn resumes_without_progress_trip_the_crash_loop_breaker() {
    let ns = Namespace::new("t2-crashloop");
    let writer = corpus(&ns, 300, true).await;
    let mut config = checkpoints(40, Some(1));
    config.max_resumes = 2;
    ns.checkpoint(Some(config));
    assert!(matches!(
        writer
            .compaction_basis()
            .prepare_text_reanalysis("body_ft")
            .await,
        Err(Error::Cancelled)
    ));
    let job = ns.jobs().await.remove(0);
    let before = search_build::counters(BuildKind::TextReanalysis);
    // Two resumes that die before their next checkpoint.
    config.stop_after = Some(0);
    ns.checkpoint(Some(config));
    for attempt in 1..=2 {
        assert!(matches!(
            writer
                .compaction_basis()
                .prepare_text_reanalysis("body_ft")
                .await,
            Err(Error::Cancelled)
        ));
        let state = search_build::latest_checkpoint(ns.store.as_ref(), &ns.paths, &job)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(state.attempts, attempt);
    }
    // The third finds no progress since the last attempt: a fresh build.
    config.stop_after = None;
    ns.checkpoint(Some(config));
    let mut writer = writer;
    let prepared = writer
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await
        .unwrap()
        .unwrap();
    assert!(!prepared.resumed());
    let after = search_build::counters(BuildKind::TextReanalysis);
    assert!(after.crashloop > before.crashloop);
    assert!(after.resumed >= before.resumed + 2);
    writer.install_text_reanalysis(prepared).await.unwrap();
    ns.wait_no_jobs().await;
    ns.checkpoint(None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_job_with_a_missing_chunk_is_rebuilt_from_scratch() {
    let ns = Namespace::new("t2-missing-chunk");
    let reference_ns = Namespace::new("t2-missing-chunk-ref");
    let mut reference = corpus(&reference_ns, 300, true).await;
    let prepared = reference
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await
        .unwrap()
        .unwrap();
    reference.install_text_reanalysis(prepared).await.unwrap();
    let expected = hits(&reference, "body_ft", TextAnalyzer::Folded).await;

    let mut writer = corpus(&ns, 300, true).await;
    ns.checkpoint(Some(checkpoints(40, Some(2))));
    assert!(matches!(
        writer
            .compaction_basis()
            .prepare_text_reanalysis("body_ft")
            .await,
        Err(Error::Cancelled)
    ));
    let job = ns.jobs().await.remove(0);
    let checkpoint = search_build::latest_checkpoint(ns.store.as_ref(), &ns.paths, &job)
        .await
        .unwrap()
        .unwrap();
    let chunk = checkpoint
        .chunk_names()
        .next()
        .expect("the checkpoint names a chunk")
        .to_owned();
    ns.store
        .delete(&ns.paths.build_chunk(&job, &chunk))
        .await
        .unwrap();
    let before = search_build::counters(BuildKind::TextReanalysis);
    ns.checkpoint(Some(checkpoints(40, None)));
    let prepared = writer
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await
        .unwrap()
        .unwrap();
    assert!(!prepared.resumed());
    assert!(search_build::counters(BuildKind::TextReanalysis).discarded > before.discarded);
    writer.install_text_reanalysis(prepared).await.unwrap();
    assert_eq!(
        hits(&writer, "body_ft", TextAnalyzer::Folded).await,
        expected
    );
    ns.wait_no_jobs().await;
    ns.checkpoint(None);
}

/// Differential: the escape hatch (`NAMIDB_SEARCH_BUILD_CHECKPOINT_SECS=0`)
/// writes nothing durable, and a build that checkpoints often without ever
/// stopping answers exactly like it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn checkpoints_off_keep_the_previous_behaviour() {
    let off_ns = Namespace::new("t2-off");
    let on_ns = Namespace::new("t2-on-no-stop");
    search_build::disable_for(&off_ns.name);
    on_ns.checkpoint(Some(checkpoints(25, None)));
    let mut off = corpus(&off_ns, 400, true).await;
    let mut on = corpus(&on_ns, 400, true).await;
    let before = search_build::counters(BuildKind::TextReanalysis);
    let prepared = off
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await
        .unwrap()
        .unwrap();
    assert!(!prepared.resumed());
    assert!(prepared.build_job().is_none());
    assert!(off_ns.jobs().await.is_empty());
    assert!(off_ns.build_leases().await.is_empty());
    off.install_text_reanalysis(prepared).await.unwrap();
    assert!(off_ns.jobs().await.is_empty());
    assert!(off_ns.build_leases().await.is_empty());

    let prepared = on
        .compaction_basis()
        .prepare_text_reanalysis("body_ft")
        .await
        .unwrap()
        .unwrap();
    assert!(!prepared.resumed());
    assert!(prepared.build_job().is_some(), "the build checkpointed");
    assert_eq!(on_ns.jobs().await.len(), 1);
    on.install_text_reanalysis(prepared).await.unwrap();
    assert!(
        search_build::counters(BuildKind::TextReanalysis).checkpoints_written
            >= before.checkpoints_written + 10
    );
    on_ns.wait_no_jobs().await;
    assert_eq!(
        hits(&on, "body_ft", TextAnalyzer::Folded).await,
        hits(&off, "body_ft", TextAnalyzer::Folded).await
    );
    off_ns.checkpoint(None);
    on_ns.checkpoint(None);
}

//! xCompat-1: `namidb-server --prepare-rollback`, the step that makes every
//! namespace of a store readable by 3.7 again after a 3.8 server ran with
//! `NAMIDB_COMMIT_ACK=body`.
//!
//! Body mode stamps every manifest it commits storage format 5 (exactly
//! 5/5/5), which 3.7 refuses. A 3.8 writer in pointer mode relaxes that stamp
//! back to what the namespace's contents need, but only when it claims the
//! namespace (its claim's repair has then published every pointer the body
//! mode owed). A multi-tenant server claims a namespace only when a request
//! opens it, and its claim is deferred behind the first reads, so "start 3.8
//! once in pointer mode" relaxed only the namespaces something opened, and a
//! stop could land before a claim finished.
//!
//! This step does not depend on what a server opens: it walks every namespace
//! of the store (or the URI's one namespace without `--multi-tenant`), reads
//! its current stamp, claims each one stamped exactly 5/5/5 with a pointer-mode
//! writer, waits for the claim to finish, and reads the stamp again. It prints
//! one line per namespace and reports whether any is still at format 5.

use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_storage::format::{StorageFormat, BODY_ACK_COMMIT_FORMAT};
use namidb_storage::manifest::ManifestStore;
use namidb_storage::{NamespacePaths, SessionCaches, WriterSession};
use object_store::ObjectStore;

/// What happened to one namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Stamped exactly 5/5/5; claimed in pointer mode and now below 5.
    Relaxed,
    /// Already readable by 3.7 (stamp below 5, or none); left untouched.
    Unchanged,
    /// Still needs format 5 or more after this step (a stamp other than an
    /// exact 5/5/5, or a claim that did not lower it).
    StillFormat5,
    /// The namespace could not be read or claimed.
    Failed,
}

impl Action {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Relaxed => "relaxed",
            Self::Unchanged => "unchanged",
            Self::StillFormat5 => "still_format_5",
            Self::Failed => "failed",
        }
    }

    /// Whether 3.7 can open the namespace after this step.
    pub fn ready(self) -> bool {
        matches!(self, Self::Relaxed | Self::Unchanged)
    }
}

/// One namespace's outcome.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub namespace: String,
    pub before: Option<StorageFormat>,
    pub after: Option<StorageFormat>,
    pub action: Action,
    pub detail: Option<String>,
}

impl Outcome {
    /// `namespace=<ns> before=<v/r/w> after=<v/r/w> action=<action>`.
    pub fn line(&self) -> String {
        let stamp = |stamp: &Option<StorageFormat>| match stamp {
            Some(s) => format!(
                "{}/{}/{}",
                s.version, s.min_reader_version, s.min_writer_version
            ),
            None => "none".to_string(),
        };
        let mut line = format!(
            "namespace={} before={} after={} action={}",
            self.namespace,
            stamp(&self.before),
            stamp(&self.after),
            self.action.as_str()
        );
        if let Some(detail) = &self.detail {
            line.push_str(&format!(" detail={detail:?}"));
        }
        line
    }
}

fn exact_body_ack(stamp: &StorageFormat) -> bool {
    stamp.version == BODY_ACK_COMMIT_FORMAT
        && stamp.min_reader_version == BODY_ACK_COMMIT_FORMAT
        && stamp.min_writer_version == BODY_ACK_COMMIT_FORMAT
}

fn needs_format5(stamp: &Option<StorageFormat>) -> bool {
    stamp
        .as_ref()
        .is_some_and(|s| s.min_reader_version >= BODY_ACK_COMMIT_FORMAT)
}

/// Why this process cannot relax a stamp: body mode on (its own claim would
/// stamp 5 again) or `NAMIDB_STORAGE_FORMAT_RELAX=0`.
pub fn refusal() -> Option<String> {
    if namidb_storage::commit_ack::body_ack_enabled() {
        return Some(
            "NAMIDB_COMMIT_ACK=body is set: run this step with NAMIDB_COMMIT_ACK unset or \
             set to pointer"
                .to_string(),
        );
    }
    if namidb_storage::background::env_flag_off(namidb_storage::format::STORAGE_FORMAT_RELAX_ENV) {
        return Some(format!(
            "{}=0 keeps the format-5 stamp: unset it for this step",
            namidb_storage::format::STORAGE_FORMAT_RELAX_ENV
        ));
    }
    None
}

/// The namespaces of a multi-tenant store (flat layout: one top-level
/// prefix per namespace), sorted. Prefixes that are not valid namespace
/// names are skipped; prefixes without a manifest are reported by
/// [`prepare_namespace`] as `None`.
pub async fn namespaces_in(store: &Arc<dyn ObjectStore>) -> anyhow::Result<Vec<String>> {
    let listing = store.list_with_delimiter(None).await?;
    let mut names: Vec<String> = listing
        .common_prefixes
        .iter()
        .filter_map(|prefix| prefix.parts().last().map(|part| part.as_ref().to_string()))
        .filter(|name| NamespaceId::new(name).is_ok())
        .collect();
    names.sort();
    names.dedup();
    Ok(names)
}

/// Prepare one namespace (see the module docs). `None` when `paths` holds
/// no namespace (no manifest pointer).
pub async fn prepare_namespace(
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
) -> Option<Outcome> {
    let namespace = paths.namespace().to_string();
    let manifests = ManifestStore::new(store.clone(), paths.clone());
    let failed = |before: Option<StorageFormat>, detail: String| Outcome {
        namespace: namespace.clone(),
        before,
        after: None,
        action: Action::Failed,
        detail: Some(detail),
    };
    let before = match manifests.load_current().await {
        Ok(loaded) => loaded.manifest.storage_format.clone(),
        Err(namidb_storage::Error::ObjectStore(object_store::Error::NotFound { .. })) => {
            return None
        }
        Err(error) => return Some(failed(None, error.to_string())),
    };
    if !before.as_ref().is_some_and(exact_body_ack) {
        let action = if needs_format5(&before) {
            Action::StillFormat5
        } else {
            Action::Unchanged
        };
        return Some(Outcome {
            namespace,
            after: before.clone(),
            before,
            action,
            detail: (action == Action::StillFormat5)
                .then(|| "not an exact 5/5/5 stamp: not written by body mode alone".to_string()),
        });
    }
    // The claim: fences any other writer, runs the stall repair (which
    // publishes every pointer body mode left owed) and commits the claim's
    // manifest with the relaxed stamp. `open_if_exists` returns once all of
    // that has landed.
    match WriterSession::open_if_exists(store.clone(), paths.clone(), SessionCaches::none()).await {
        Ok(Some(writer)) => drop(writer),
        Ok(None) => return None,
        Err(error) => return Some(failed(before, error.to_string())),
    }
    let after = match manifests.load_current().await {
        Ok(loaded) => loaded.manifest.storage_format.clone(),
        Err(error) => return Some(failed(before, error.to_string())),
    };
    let action = if needs_format5(&after) {
        Action::StillFormat5
    } else {
        Action::Relaxed
    };
    Some(Outcome {
        namespace,
        before,
        after,
        action,
        detail: None,
    })
}

/// Prepare every namespace of `store` (multi-tenant flat layout).
pub async fn prepare_store(store: Arc<dyn ObjectStore>) -> anyhow::Result<Vec<Outcome>> {
    let mut outcomes = Vec::new();
    for name in namespaces_in(&store).await? {
        let paths = NamespacePaths::new("", NamespaceId::new(&name)?);
        if let Some(outcome) = prepare_namespace(store.clone(), paths).await {
            outcomes.push(outcome);
        }
    }
    Ok(outcomes)
}

/// `namidb-server --prepare-rollback`: print one line per namespace and a
/// summary; the process exit code (0 when every namespace can be opened by
/// 3.7, 2 when one is still at format 5 or failed).
pub async fn run_cli(store_uri: &str, multi_tenant: bool) -> anyhow::Result<i32> {
    if let Some(reason) = refusal() {
        anyhow::bail!("--prepare-rollback: {reason}");
    }
    let outcomes = if multi_tenant {
        prepare_store(namidb_storage::parse_store(store_uri)?).await?
    } else {
        let (store, paths) = namidb_storage::parse_uri(store_uri)?;
        prepare_namespace(store, paths).await.into_iter().collect()
    };
    for outcome in &outcomes {
        println!("{}", outcome.line());
    }
    let blocked = outcomes.iter().filter(|o| !o.action.ready()).count();
    println!(
        "prepare-rollback: {} namespaces, {} relaxed, {} still need format 5 or failed",
        outcomes.len(),
        outcomes
            .iter()
            .filter(|o| o.action == Action::Relaxed)
            .count(),
        blocked
    );
    Ok(if blocked == 0 { 0 } else { 2 })
}

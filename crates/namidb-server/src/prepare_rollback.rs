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
//! the stamps a 3.7 claim would meet (the current manifest's, and those of
//! any manifest body above the current pointer: a body-acknowledged commit or
//! claim whose pointer never landed, which 3.7's stall repair reads and
//! refuses), claims each namespace where one of them is exactly 5/5/5 with a
//! pointer-mode writer, waits for the claim to finish, and reads the stamps
//! again. It prints one line per namespace and reports whether any is still
//! at format 5.

use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_storage::format::{StorageFormat, BODY_ACK_COMMIT_FORMAT};
use namidb_storage::manifest::{Manifest, ManifestStore};
use namidb_storage::{NamespacePaths, SessionCaches, WriterSession};
use object_store::{ObjectStore, ObjectStoreExt};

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
        let mut line = format!(
            "namespace={} before={} after={} action={}",
            self.namespace,
            stamp_text(&self.before),
            stamp_text(&self.after),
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
        .filter_map(|prefix| {
            prefix
                .parts()
                .next_back()
                .map(|part| part.as_ref().to_string())
        })
        .filter(|name| NamespaceId::new(name).is_ok())
        .collect();
    names.sort();
    names.dedup();
    Ok(names)
}

/// The stamps a 3.7 claim of a namespace meets: the current manifest's (the
/// one the pointer family names) and those of the manifest bodies above it,
/// which a body-acknowledged commit or claim leaves when its pointer never
/// landed (a stop or crash in body mode). 3.7's stall repair reads those
/// bodies and refuses a format-5 one, so they count as much as the current
/// manifest (xCompat-1, found on a body-mode server that opened a namespace
/// and stopped before the claim's pointer landed: its pointer still named a
/// 2/2/2 manifest above which sat a 5/5/5 body).
#[derive(Debug, Clone)]
struct Stamps {
    current: Option<StorageFormat>,
    /// `(version, stamp)` of every parsable body above the current version.
    unpublished: Vec<(u64, Option<StorageFormat>)>,
}

impl Stamps {
    /// The stamp a reader meets last: the newest unpublished body's, else
    /// the current manifest's.
    fn newest(&self) -> Option<StorageFormat> {
        match self.unpublished.last() {
            Some((_, stamp)) => stamp.clone(),
            None => self.current.clone(),
        }
    }

    fn all(&self) -> impl Iterator<Item = &Option<StorageFormat>> {
        std::iter::once(&self.current).chain(self.unpublished.iter().map(|(_, stamp)| stamp))
    }

    /// One of them is the body-mode stamp: a pointer-mode claim relaxes it.
    fn any_body_ack(&self) -> bool {
        self.all()
            .any(|stamp| stamp.as_ref().is_some_and(exact_body_ack))
    }

    /// One of them needs format 5 or newer: 3.7 refuses the namespace.
    fn needs_format5(&self) -> bool {
        self.all().any(needs_format5)
    }

    fn detail(&self) -> Option<String> {
        (!self.unpublished.is_empty()).then(|| {
            format!(
                "manifest bodies above the current pointer: {}",
                self.unpublished
                    .iter()
                    .map(|(version, stamp)| format!("v{version} {}", stamp_text(stamp)))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
    }
}

fn stamp_text(stamp: &Option<StorageFormat>) -> String {
    match stamp {
        Some(s) => format!(
            "{}/{}/{}",
            s.version, s.min_reader_version, s.min_writer_version
        ),
        None => "none".to_string(),
    }
}

/// `manifest/v<16 hex>.json` -> its version.
fn body_version(name: &str) -> Option<u64> {
    let hex = name.strip_prefix('v')?.strip_suffix(".json")?;
    (hex.len() == 16)
        .then(|| u64::from_str_radix(hex, 16).ok())
        .flatten()
}

/// The namespace's [`Stamps`]; `Ok(None)` when it has no manifest pointer.
async fn stamps(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    manifests: &ManifestStore,
) -> Result<Option<Stamps>, String> {
    let loaded = match manifests.load_current().await {
        Ok(loaded) => loaded,
        Err(namidb_storage::Error::ObjectStore(object_store::Error::NotFound { .. })) => {
            return Ok(None)
        }
        Err(error) => return Err(error.to_string()),
    };
    let current_version = loaded.manifest.version;
    let listing = store
        .list_with_delimiter(Some(&paths.manifest_dir()))
        .await
        .map_err(|error| error.to_string())?;
    let mut above: Vec<u64> = listing
        .objects
        .iter()
        .filter_map(|meta| meta.location.filename().and_then(body_version))
        .filter(|version| *version > current_version)
        .collect();
    above.sort_unstable();
    let mut unpublished = Vec::new();
    for version in above {
        let body = match store.get(&paths.manifest_version(version)).await {
            Ok(got) => got.bytes().await.map_err(|error| error.to_string())?,
            // Published or deleted by a claim's repair since the listing.
            Err(object_store::Error::NotFound { .. }) => continue,
            Err(error) => return Err(error.to_string()),
        };
        // Not a manifest: no protocol writer made it, 3.7 ignores it too.
        if let Ok(manifest) = serde_json::from_slice::<Manifest>(&body) {
            unpublished.push((version, manifest.storage_format));
        }
    }
    Ok(Some(Stamps {
        current: loaded.manifest.storage_format.clone(),
        unpublished,
    }))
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
    let before = match stamps(&store, &paths, &manifests).await {
        Ok(Some(found)) => found,
        Ok(None) => return None,
        Err(error) => return Some(failed(None, error)),
    };
    if !before.any_body_ack() {
        let action = if before.needs_format5() {
            Action::StillFormat5
        } else {
            Action::Unchanged
        };
        let detail = match (action, before.detail()) {
            (Action::StillFormat5, _) => {
                Some("not an exact 5/5/5 stamp: not written by body mode alone".to_string())
            }
            (_, detail) => detail,
        };
        return Some(Outcome {
            namespace,
            before: before.newest(),
            after: before.newest(),
            action,
            detail,
        });
    }
    // The claim: fences any other writer, runs the stall repair (which
    // publishes every pointer body mode left owed, or removes a body that
    // was never acknowledged) and commits the claim's manifest with the
    // relaxed stamp. `open_if_exists` returns once all of that has landed.
    match WriterSession::open_if_exists(store.clone(), paths.clone(), SessionCaches::none()).await {
        Ok(Some(writer)) => drop(writer),
        Ok(None) => return None,
        Err(error) => return Some(failed(before.newest(), error.to_string())),
    }
    let after = match stamps(&store, &paths, &manifests).await {
        Ok(Some(found)) => found,
        Ok(None) => return Some(failed(before.newest(), "the namespace disappeared".into())),
        Err(error) => return Some(failed(before.newest(), error)),
    };
    let action = if after.needs_format5() {
        Action::StillFormat5
    } else {
        Action::Relaxed
    };
    Some(Outcome {
        namespace,
        before: before.newest(),
        after: after.newest(),
        action,
        detail: after.detail().or_else(|| before.detail()),
    })
}

/// Exit code of `--prepare-rollback` when it found no namespace to check: a
/// wrong store URI, a mistyped `ns=`, or an empty store. Not 0, so a typo
/// does not pass the check while the real store stays at format 5.
pub const EXIT_NO_NAMESPACE: i32 = 3;

/// Prepare every namespace of `store` (multi-tenant flat layout).
pub async fn prepare_store(store: Arc<dyn ObjectStore>) -> anyhow::Result<Vec<Outcome>> {
    Ok(prepare_listed(store).await?.0)
}

/// [`prepare_store`], plus how many top-level prefixes were listed.
async fn prepare_listed(store: Arc<dyn ObjectStore>) -> anyhow::Result<(Vec<Outcome>, usize)> {
    let names = namespaces_in(&store).await?;
    let mut outcomes = Vec::new();
    for name in &names {
        let paths = NamespacePaths::new("", NamespaceId::new(name)?);
        if let Some(outcome) = prepare_namespace(store.clone(), paths).await {
            outcomes.push(outcome);
        }
    }
    Ok((outcomes, names.len()))
}

/// `namidb-server --prepare-rollback`: print one line per namespace and a
/// summary; the process exit code (0 when every namespace can be opened by
/// 3.7, 2 when one is still at format 5 or failed, [`EXIT_NO_NAMESPACE`]
/// when there was no namespace to check).
pub async fn run_cli(store_uri: &str, multi_tenant: bool) -> anyhow::Result<i32> {
    if let Some(reason) = refusal() {
        anyhow::bail!("--prepare-rollback: {reason}");
    }
    let outcomes = if multi_tenant {
        let (outcomes, listed) = prepare_listed(namidb_storage::parse_store(store_uri)?).await?;
        if outcomes.is_empty() {
            // The URI is not printed: it can carry credentials.
            eprintln!(
                "prepare-rollback: no namespace found: the store lists {listed} top-level \
                 prefixes and none holds a manifest. Check --store (a wrong or empty \
                 store has nothing this step can check)."
            );
            return Ok(EXIT_NO_NAMESPACE);
        }
        outcomes
    } else {
        let (store, paths) = namidb_storage::parse_uri(store_uri)?;
        let namespace = paths.namespace().to_string();
        match prepare_namespace(store, paths).await {
            Some(outcome) => vec![outcome],
            None => {
                eprintln!(
                    "prepare-rollback: no namespace found: namespace {namespace} has no \
                     manifest in this store. Check --store and its ns= (add \
                     --multi-tenant to check every namespace of the store)."
                );
                return Ok(EXIT_NO_NAMESPACE);
            }
        }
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

//! 3.6 gate round 3 (claim): find the head of the pointer family after a
//! lost create without listing the family.
//!
//! A lost body or pointer create (a competitor, or the orphan body of an
//! interrupted commit) used to reload through [`ManifestStore::load_current`],
//! a LIST of `manifest/pointer/`. With restore points kept for days that
//! family holds one object per committed version, so every lost round of a
//! claim (two before an orphan is adopted after a crash) cost a listing that
//! grows with the store's age: about 10 s per round at 10k versions on an
//! S3-compatible store, with reads and writes held for the whole claim.
//!
//! The head is found instead from what the caller already holds, a pointer
//! it read (the base it lost on), and the advisory `current.json`:
//!
//! 1. GET the advisory and HEAD `p<known+1>` together (one round trip).
//! 2. Start from the higher of the advisory's version and `known`. The
//!    janitor keeps every pointer at or above the advisory it read, and the
//!    family is contiguous above its horizon, so that start exists (or the
//!    namespace was dropped, which falls back below) and
//!    [`ManifestStore::newer_pointer`] finds the head with O(log Δ) HEADs.
//! 3. GET the head pointer (its epoch is the head's epoch) unless it is the
//!    pointer already in hand.
//!
//! Anything the advisory route cannot vouch for (no advisory, an unreadable
//! one, a head pointer that vanished) falls back to the LIST route, as
//! [`ManifestStore::load_current_fast`] does. The request count therefore
//! does not depend on how many versions the family holds.
//!
//! `NAMIDB_CAS_LOSS_RESOLVE=list` restores the 3.6.0-rc3 behaviour (a full
//! `load_current` per lost create).

use object_store::ObjectStoreExt as _;

use super::{LoadedManifest, ManifestPointer, ManifestStore};
use crate::error::{Error, Result};

impl ManifestStore {
    /// The head pointer of the family, found from `known` (a pointer this
    /// caller read) and the advisory without a LIST; see the module docs.
    pub(crate) async fn resolve_head_pointer(
        &self,
        known: &ManifestPointer,
    ) -> Result<ManifestPointer> {
        if cas_loss_resolve_lists() {
            return Ok(self.load_pointer().await?.0);
        }
        let advisory = async {
            match self.store.get(&self.paths.current_pointer()).await {
                Ok(res) => Ok(serde_json::from_slice::<ManifestPointer>(&res.bytes().await?).ok()),
                Err(object_store::Error::NotFound { .. }) => Ok(None),
                Err(e) => Err(Error::ObjectStore(e)),
            }
        };
        let next_of_known = self.newer_pointer(known.version);
        let (advisory, next_of_known) = futures::join!(advisory, next_of_known);
        let Some(advisory) = advisory? else {
            // A legacy namespace (no family) or a missing advisory: nothing
            // vouches for a start but the LIST.
            return Ok(self.load_pointer().await?.0);
        };
        let head = if advisory.version > known.version {
            // `known` may sit below the sweep horizon (a stale base), where
            // `p<known+1>` proves nothing; the advisory's version does not.
            self.newer_pointer(advisory.version)
                .await?
                .unwrap_or(advisory.version)
        } else {
            next_of_known?.unwrap_or(known.version)
        };
        if head == known.version {
            return Ok(known.clone());
        }
        match self.pointer_at(head).await? {
            Some(pointer) if pointer.version == head => Ok(pointer),
            // Gone since the HEAD (a far newer sweep, or a dropped and
            // recreated namespace) or malformed: the LIST decides.
            _ => Ok(self.load_pointer().await?.0),
        }
    }

    /// The current manifest, found from `known` (a manifest this caller
    /// loaded) without a LIST of the pointer family. Returns `known` itself
    /// when it is still the head: a pointer and the body it names are both
    /// Create-only, so the manifest at a version never changes.
    pub(crate) async fn load_current_after(
        &self,
        known: &LoadedManifest,
    ) -> Result<LoadedManifest> {
        if cas_loss_resolve_lists() {
            return self.load_current().await;
        }
        let head = self.resolve_head_pointer(&known.pointer).await?;
        if head == known.pointer {
            return Ok(known.clone());
        }
        self.load_at_pointer(head.version).await
    }
}

/// `NAMIDB_CAS_LOSS_RESOLVE=list`: a lost create (and a claim round after
/// one) reloads the head through a LIST of the pointer family, as
/// 3.6.0-rc3 and 3.5 did.
fn cas_loss_resolve_lists() -> bool {
    static LIST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LIST.get_or_init(|| {
        std::env::var("NAMIDB_CAS_LOSS_RESOLVE")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("list"))
    })
}

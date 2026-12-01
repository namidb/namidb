//! Batched, identity-only incident-edge discovery for `DELETE` and
//! `DETACH DELETE`.
//!
//! Deleting a node needs the `(src, dst)` identity of every live edge that
//! touches it, per edge type and direction, and nothing else. The per-node
//! route (`out_edges` / `in_edges`) paid, for every deleted node, every
//! observed edge type and both directions: a full property hydration of
//! each adjacency it found, one bloom probe per candidate SST, one ranged
//! lookup per admitting SST, and, for the inverse direction, a walk over
//! every memtable edge of the type. The last term grew with the tombstones
//! the delete itself staged, so a large delete was quadratic.
//!
//! [`Snapshot::batch_incident_edges`] answers the same question for a whole
//! batch of keys in one pass per `(edge_type, direction)`:
//!
//! * the committed memtable and the staged overlay are walked once for the
//! batch (forward probes stay on the ordered `(type, src)` prefix);
//! * each candidate SST is opened once, its bloom filter is consulted once
//! per key, and the keys it admits are resolved either by one sequential
//! ranged scan of the SST (when the SST is small next to the batch) or by
//! concurrent point lookups that read topology only, never property pages;
//! * versions are reconciled last-write-wins by LSN exactly like
//! `sorted_partners_via_sst`, so the answer equals the union of the per-key
//! identity lookups.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use futures::stream::{self, StreamExt, TryStreamExt};
use uuid::Uuid;

use namidb_core::NodeId;

use super::Snapshot;
use crate::error::Result;
use crate::manifest::SstKind;
use crate::memtable::{MemKey, MemOp};
use crate::sst::edges::reader::EdgeRowProjection;
use crate::sst::edges::EdgeDirection;

/// Edges one ranged chunk of an SST scan reads.
const SCAN_CHUNK_EDGES: u64 = 8192;
/// An SST is scanned whole, instead of probed key by key, when it holds at
/// most this many edges per batch key it admits. A point lookup costs about
/// five ranged reads; a scan chunk about six for [`SCAN_CHUNK_EDGES`] edges,
/// so below this ratio the scan issues far fewer requests and reads at most
/// a few KiB per wanted key.
const DEFAULT_SCAN_EDGES_PER_KEY: u64 = 512;
const SCAN_EDGES_PER_KEY_ENV: &str = "NAMIDB_DELETE_SCAN_EDGES_PER_KEY";
/// Point lookups in flight per SST, and SSTs in flight per call.
const POINT_LOOKUP_CONCURRENCY: usize = 8;
const SST_CONCURRENCY: usize = 4;

static CALLS: AtomicU64 = AtomicU64::new(0);
static KEYS: AtomicU64 = AtomicU64::new(0);
static SST_SCANS: AtomicU64 = AtomicU64::new(0);
static SST_POINT_LOOKUPS: AtomicU64 = AtomicU64::new(0);

/// Process-wide counters of [`Snapshot::batch_incident_edges`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IncidentBatchStats {
    /// Batched discovery calls (one per edge type and direction per batch).
    pub calls: u64,
    /// Keys those calls covered.
    pub keys: u64,
    /// SSTs answered by one sequential ranged scan.
    pub sst_scans: u64,
    /// Per-key topology lookups issued against SSTs.
    pub sst_point_lookups: u64,
}

/// Current values of the incident-batch counters.
pub fn incident_batch_stats() -> IncidentBatchStats {
    IncidentBatchStats {
        calls: CALLS.load(Ordering::Relaxed),
        keys: KEYS.load(Ordering::Relaxed),
        sst_scans: SST_SCANS.load(Ordering::Relaxed),
        sst_point_lookups: SST_POINT_LOOKUPS.load(Ordering::Relaxed),
    }
}

fn scan_edges_per_key() -> u64 {
    std::env::var(SCAN_EDGES_PER_KEY_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_SCAN_EDGES_PER_KEY)
}

/// `(key, partner)` -> `(lsn, live)`, the last-write-wins state.
type Winners = BTreeMap<([u8; 16], [u8; 16]), (u64, bool)>;

/// Same rule as `sorted_partners_inner`: an entry replaces the current
/// winner only with a strictly higher LSN.
fn offer(latest: &mut Winners, key: [u8; 16], partner: [u8; 16], lsn: u64, live: bool) {
    match latest.get(&(key, partner)) {
        Some((existing, _)) if *existing >= lsn => {}
        _ => {
            latest.insert((key, partner), (lsn, live));
        }
    }
}

impl Snapshot<'_> {
    /// Every live `(src, dst)` edge of `edge_type` incident to any of `keys`
    /// along `direction` (`Forward`: the keys are sources; `Inverse`: the keys
    /// are destinations), with the memtable and the staged overlay applied
    /// last-write-wins and tombstones removed. Identity only: no property is
    /// read. Sorted by `(src, dst)`, without duplicates.
    ///
    /// Equivalent to the union over `keys` of
    /// [`Self::sorted_partners_via_sst`], at one memtable pass and one SST
    /// open per batch instead of one per key.
    pub async fn batch_incident_edges(
        &self,
        edge_type: &str,
        keys: &[NodeId],
        direction: EdgeDirection,
    ) -> Result<Vec<(NodeId, NodeId)>> {
        namidb_core::profile_scope!("Snapshot::batch_incident_edges");
        let wanted: BTreeSet<[u8; 16]> = keys.iter().map(|key| *key.as_bytes()).collect();
        if wanted.is_empty() {
            return Ok(Vec::new());
        }
        CALLS.fetch_add(1, Ordering::Relaxed);
        KEYS.fetch_add(wanted.len() as u64, Ordering::Relaxed);
        let mut latest: Winners = BTreeMap::new();

        // 1. Committed memtable, then the staged overlay. Forward probes use
        // the ordered `(type, src)` prefix per key; inverse probes cannot, so
        // the type's range is walked ONCE for the whole batch.
        match direction {
            EdgeDirection::Forward => {
                for (index, key) in wanted.iter().enumerate() {
                    if index % crate::cancel::CHECK_STRIDE == 0 {
                        crate::cancel::check()?;
                    }
                    let node = NodeId::from_uuid(Uuid::from_bytes(*key));
                    for (mk, entry) in self.edge_mem_entries_for_key(edge_type, node, direction) {
                        let MemKey::Edge {
                            edge_type: et,
                            src,
                            dst,
                        } = mk
                        else {
                            continue;
                        };
                        if et != edge_type || src.as_bytes() != key {
                            continue;
                        }
                        let live = matches!(entry.op, MemOp::Upsert(_));
                        offer(&mut latest, *key, *dst.as_bytes(), entry.lsn, live);
                    }
                }
            }
            EdgeDirection::Inverse => {
                for (index, (mk, entry)) in self.edge_mem_entries_for_type(edge_type).enumerate() {
                    if index % crate::cancel::CHECK_STRIDE == 0 {
                        crate::cancel::check()?;
                    }
                    let MemKey::Edge {
                        edge_type: et,
                        src,
                        dst,
                    } = mk
                    else {
                        continue;
                    };
                    if et != edge_type || !wanted.contains(dst.as_bytes()) {
                        continue;
                    }
                    let live = matches!(entry.op, MemOp::Upsert(_));
                    offer(
                        &mut latest,
                        *dst.as_bytes(),
                        *src.as_bytes(),
                        entry.lsn,
                        live,
                    );
                }
            }
        }

        // 2. SSTs: group the keys by the candidate SSTs whose key range can
        // hold them, so each SST is opened and probed once for the batch.
        let kind = match direction {
            EdgeDirection::Forward => SstKind::EdgesFwd,
            EdgeDirection::Inverse => SstKind::EdgesInv,
        };
        let mut by_sst: BTreeMap<usize, Vec<[u8; 16]>> = BTreeMap::new();
        for key in &wanted {
            for idx in self.manifest.index.lookup_candidates(
                &self.manifest.manifest.ssts,
                kind,
                edge_type,
                key,
            ) {
                by_sst.entry(idx).or_default().push(*key);
            }
        }
        let per_key = scan_edges_per_key();
        // 3.6 review: charge and fold each SST's rows as it finishes rather
        // than collecting every SST's rows before the first charge.
        let mut results = stream::iter(by_sst)
            .map(|(idx, sst_keys)| self.incident_rows_in_sst(idx, sst_keys, per_key))
            .buffer_unordered(SST_CONCURRENCY);
        let mut meter = crate::cancel::RetainMeter::new();
        while let Some(rows) = results.next().await {
            let rows: Vec<EdgeRowProjection> = rows?;
            if meter.active() {
                meter.add(rows.len() * std::mem::size_of::<EdgeRowProjection>())?;
            }
            for row in rows {
                offer(
                    &mut latest,
                    row.key_id,
                    row.partner_id,
                    row.lsn,
                    !row.tombstone,
                );
            }
        }

        // 3. Live winners as (src, dst).
        let mut out: Vec<(NodeId, NodeId)> = Vec::new();
        for ((key, partner), (_lsn, live)) in latest {
            if !live {
                continue;
            }
            let key = NodeId::from_uuid(Uuid::from_bytes(key));
            let partner = NodeId::from_uuid(Uuid::from_bytes(partner));
            out.push(match direction {
                EdgeDirection::Forward => (key, partner),
                EdgeDirection::Inverse => (partner, key),
            });
            if meter.active() {
                meter.add(std::mem::size_of::<(NodeId, NodeId)>())?;
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    /// The `(key, partner, lsn, tombstone)` rows of one SST for the admitted
    /// subset of `keys`. Tombstoned rows are kept: they shadow older SSTs.
    async fn incident_rows_in_sst(
        &self,
        idx: usize,
        keys: Vec<[u8; 16]>,
        scan_edges_per_key: u64,
    ) -> Result<Vec<EdgeRowProjection>> {
        crate::cancel::check()?;
        let desc = &self.manifest.manifest.ssts[idx];
        let admitted: Vec<[u8; 16]> = match self.bloom_filter(desc).await? {
            Some(filter) => keys
                .into_iter()
                .filter(|key| filter.contains(key))
                .collect(),
            None => keys,
        };
        if admitted.is_empty() {
            return Ok(Vec::new());
        }
        let absolute = format!("{}/{}", self.paths.namespace_prefix().as_ref(), desc.path);
        let reader = self.fetch_paged_edge_reader(&absolute).await?;
        let key_count = reader.key_count();
        if key_count == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let scan = scan_edges_per_key > 0
            && reader.edge_count() <= (admitted.len() as u64).saturating_mul(scan_edges_per_key);
        if scan {
            SST_SCANS.fetch_add(1, Ordering::Relaxed);
            let wanted: HashSet<[u8; 16]> = admitted.into_iter().collect();
            let mut next = 0u64;
            while next < key_count {
                crate::cancel::check()?;
                let (rows, _first_edge, end) =
                    reader.read_key_chunk(next, SCAN_CHUNK_EDGES).await?;
                out.extend(rows.into_iter().filter(|row| wanted.contains(&row.key_id)));
                if end <= next {
                    break;
                }
                next = end;
            }
            return Ok(out);
        }
        SST_POINT_LOOKUPS.fetch_add(admitted.len() as u64, Ordering::Relaxed);
        let reader = &reader;
        let lookups: Vec<([u8; 16], Option<crate::sst::edges::reader::EdgeLookup>)> =
            stream::iter(admitted)
                .map(|key| async move {
                    crate::cancel::check()?;
                    Ok::<_, crate::error::Error>((key, reader.lookup(&key).await?))
                })
                .buffer_unordered(POINT_LOOKUP_CONCURRENCY)
                .try_collect()
                .await?;
        for (key, lookup) in lookups {
            let Some(lookup) = lookup else {
                continue;
            };
            for (i, partner) in lookup.partners.into_iter().enumerate() {
                out.push(EdgeRowProjection {
                    key_id: key,
                    partner_id: partner,
                    lsn: lookup.lsns[i],
                    tombstone: lookup.tombstones[i],
                });
            }
        }
        Ok(out)
    }
}

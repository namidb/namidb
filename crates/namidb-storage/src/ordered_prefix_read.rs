//! Ordered String-property prefix: the first `limit` live nodes of a label in
//! ascending order of an indexed String property, read from the per-SST
//! equality sidecars (`ORDER BY n.key SKIP s LIMIT l`).
//!
//! The sidecars hold `(value, NodeId)` postings in key order, so a k-way merge
//! positions by value. A posting is only a candidate: the id-primary sidecar
//! files every label's rows, and an SST's posting goes stale when a newer SST
//! or the memtable rewrote the node. 3.5.4 proved each candidate by hydrating
//! the whole node and comparing the property, so `SKIP 200000` decoded and
//! charged 200,000 full nodes (text, embeddings) and failed the query's memory
//! budget. [`OrderedPrefixMode::Light`] proves a candidate from metadata
//! instead:
//!
//! * the posting's value is the newest version's value when no newer SST and
//!   no memtable entry can hold the id (always true on a disjoint generation:
//!   one physical version per id), checked with the newer SSTs' bloom filter
//!   and node locator, which list every row, tombstones included;
//! * the node carries the label when the source SST's label sidecar says so.
//!
//! Whatever cannot be proven that way (a memtable entry, a newer version, a
//! missing sidecar, a raw String key that could alias a tagged ScalarV1 key)
//! is hydrated, without charging the query's retained-memory account: the
//! views are dropped inside the loop. When proving the prefix would hydrate
//! more candidates than a projected scan of the label costs, the prefix
//! declines and the caller scans (`max(4096, population / 8)`).
//!
//! Confirmations are remembered across the geometric widening restarts, so a
//! widened pass proves only the candidates it had not seen.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use namidb_core::{NodeId, Value};

use super::{
    batch_lookup_chunk_size, node_sst_can_contain_label, optional_accelerator_fallback,
    ordered_prefix_initial_capacity, string_property_sidecar, NodeView, OrderedStringPostingCursor,
    Snapshot, StringPropertySidecar,
};
use crate::cache::{EqualityPropertySidecar, UniquePropertySidecar};
use crate::error::Result;
use crate::manifest::{EqualityIndexDescriptor, EqualityKeyEncoding, PropertyIndexFormat};
use crate::row_route::{record_ordered, OrderedPrefixRoute};

/// How the ordered prefix proves its candidates live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderedPrefixMode {
    /// Metadata proof with a hydrating fallback and a cost switch (default).
    Light,
    /// Hydrate every candidate, without charging the query's retained-memory
    /// account, remembering confirmations across widenings.
    Hydrate,
    /// 3.5.4 exactly: hydrate and charge every candidate, restart widenings
    /// from scratch; the executor also hydrates the whole `SKIP + LIMIT`
    /// prefix again.
    Legacy,
}

impl OrderedPrefixMode {
    /// `NAMIDB_ORDERED_PREFIX=light|hydrate|legacy` (default `light`).
    pub const ENV: &'static str = "NAMIDB_ORDERED_PREFIX";

    /// The process-wide mode from [`Self::ENV`], read once.
    pub fn from_env() -> Self {
        static MODE: OnceLock<OrderedPrefixMode> = OnceLock::new();
        *MODE.get_or_init(|| Self::parse(std::env::var(Self::ENV).ok().as_deref()))
    }

    /// Parse a mode; anything unrecognised is the default.
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|raw| raw.trim().to_ascii_lowercase()).as_deref() {
            Some("hydrate") => OrderedPrefixMode::Hydrate,
            Some("legacy" | "3.5.4" | "off" | "0") => OrderedPrefixMode::Legacy,
            _ => OrderedPrefixMode::Light,
        }
    }
}

/// Bounds of a keyset page over the ordered String prefix
/// (`WHERE n.key > $last ORDER BY n.key LIMIT l`): each bound is
/// `(value, inclusive)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OrderedKeyRange {
    pub lower: Option<(String, bool)>,
    pub upper: Option<(String, bool)>,
}

impl OrderedKeyRange {
    /// Whether `value` falls below the lower bound.
    fn below_lower(&self, value: &str) -> bool {
        self.lower.as_ref().is_some_and(|(bound, inclusive)| {
            value < bound.as_str() || (!inclusive && value == bound.as_str())
        })
    }

    /// Whether `value` (and so everything after it) lies past the upper bound.
    fn past_upper(&self, value: &str) -> bool {
        self.upper.as_ref().is_some_and(|(bound, inclusive)| {
            value > bound.as_str() || (!inclusive && value == bound.as_str())
        })
    }

    /// Whether no String can satisfy both bounds.
    fn is_empty(&self) -> bool {
        match (&self.lower, &self.upper) {
            (Some((lo, lo_inc)), Some((hi, hi_inc))) => {
                lo > hi || (lo == hi && !(*lo_inc && *hi_inc))
            }
            _ => false,
        }
    }
}

/// Fewest hydrations the light mode may spend before its cost switch
/// declines, whatever the label's size: a small label answers either way in
/// milliseconds.
const MIN_ORDERED_PREFIX_HYDRATIONS: usize = 4096;

/// Candidates proven per storage pass (one label-sidecar probe, or one
/// batched point read for the hydrating fallback).
const CONFIRM_BATCH: usize = 256;

/// The sidecars in scope, each with the node SST it belongs to.
struct OrderedSidecars<'s> {
    unique: Vec<(usize, Arc<UniquePropertySidecar>)>,
    equality: Vec<(usize, &'s EqualityIndexDescriptor)>,
    memtable: Option<Arc<EqualityPropertySidecar>>,
}

impl OrderedSidecars<'_> {
    fn sst_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.unique
            .iter()
            .map(|(idx, _)| *idx)
            .chain(self.equality.iter().map(|(idx, _)| *idx))
    }
}

/// One merge input of a pass.
struct PassSource {
    cursor: OrderedStringPostingCursor,
    /// Node SST the postings come from; `None` for the memtable claimants.
    sst: Option<usize>,
    /// ScalarV1 keys: a raw String key may alias a tagged non-String key.
    tagged: bool,
}

/// One merged candidate awaiting proof.
struct Candidate {
    value: String,
    id: NodeId,
    sst: Option<usize>,
    tagged: bool,
    /// `Some(live)` once proven either way.
    state: Option<bool>,
}

/// Whether a raw ScalarV1 key could also be the encoding of a non-String
/// value (`b:0`, `n:<16 hex>`, `x:<hex pairs>`, `d:<8 hex>`, `t:<16 hex>`).
/// ScalarV1 keeps String keys raw, so only hydration tells such a key apart.
fn scalar_key_may_be_tagged(key: &str) -> bool {
    let bytes = key.as_bytes();
    if bytes.len() < 2 || bytes[1] != b':' {
        return false;
    }
    let hex = |rest: &[u8]| {
        rest.iter()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    };
    let rest = &bytes[2..];
    match bytes[0] {
        b'b' => rest == b"0" || rest == b"1",
        b'n' | b't' => rest.len() == 16 && hex(rest),
        b'd' => rest.len() == 8 && hex(rest),
        b'x' => rest.len().is_multiple_of(2) && hex(rest),
        _ => false,
    }
}

impl Snapshot<'_> {
    /// The first `limit` live `label` nodes in ascending `property` order, as
    /// `(value, id)` pairs, from a complete String equality index.
    ///
    /// `None` when the property is not a declared String index, a relevant
    /// SST lacks a compatible sidecar, the non-null indexed prefix is shorter
    /// than `limit` (the ordinary scan must then place NULL / missing values
    /// at the end of ascending order), or, in [`OrderedPrefixMode::Light`],
    /// when proving the prefix costs more than scanning the label.
    pub async fn ordered_node_entries_by_string_property(
        &self,
        label: &str,
        property: &str,
        limit: usize,
        mode: OrderedPrefixMode,
    ) -> Result<Option<Vec<(String, NodeId)>>> {
        self.ordered_node_entries_impl(label, property, None, limit, mode)
            .await
    }

    /// The first `limit` live `label` nodes whose String `property` lies in
    /// `range`, in ascending order, as `(value, id)` pairs (keyset
    /// pagination, 3.6). Each sidecar is entered at the lower bound, so a page
    /// costs its own postings whatever its depth.
    ///
    /// Unlike the unbounded prefix, a short answer is complete: NULL and
    /// missing values never satisfy a range. `None` in the same cases as
    /// [`Self::ordered_node_entries_by_string_property`], and always in
    /// [`OrderedPrefixMode::Legacy`] (3.5.4 had no keyset route).
    pub async fn ordered_node_entries_by_string_property_in_range(
        &self,
        label: &str,
        property: &str,
        range: &OrderedKeyRange,
        limit: usize,
        mode: OrderedPrefixMode,
    ) -> Result<Option<Vec<(String, NodeId)>>> {
        if mode == OrderedPrefixMode::Legacy {
            return Ok(None);
        }
        self.ordered_node_entries_impl(label, property, Some(range), limit, mode)
            .await
    }

    async fn ordered_node_entries_impl(
        &self,
        label: &str,
        property: &str,
        range: Option<&OrderedKeyRange>,
        limit: usize,
        mode: OrderedPrefixMode,
    ) -> Result<Option<Vec<(String, NodeId)>>> {
        namidb_core::profile_scope!("Snapshot::ordered_node_entries_by_string_property");
        self.telemetry(|t| t.record_ordered_prefix_call());
        if limit == 0 {
            return Ok(Some(Vec::new()));
        }
        let indexed_string = self
            .manifest
            .manifest
            .schema
            .label(label)
            .and_then(|def| def.properties.iter().find(|p| p.name == property))
            .is_some_and(|p| {
                // A pending placeholder `Utf8` is not a String declaration:
                // the shared sidecar may file numeric keys for this name.
                (p.indexed || p.unique)
                    && !p.type_pending
                    && matches!(
                        p.data_type,
                        namidb_core::DataType::Utf8 | namidb_core::DataType::LargeUtf8
                    )
            });
        if !indexed_string {
            return Ok(None);
        }
        let Some(sidecars) = self.ordered_prefix_sidecars(label, property).await? else {
            return Ok(None);
        };
        if range.is_some_and(OrderedKeyRange::is_empty) {
            return Ok(Some(Vec::new()));
        }
        match mode {
            OrderedPrefixMode::Legacy => {
                self.ordered_prefix_legacy(label, property, limit, &sidecars)
                    .await
            }
            OrderedPrefixMode::Hydrate | OrderedPrefixMode::Light => {
                self.ordered_prefix_proven(
                    label,
                    property,
                    range,
                    limit,
                    &sidecars,
                    mode == OrderedPrefixMode::Light,
                )
                .await
            }
        }
    }

    /// Collect the sidecars of every node SST that can hold `label`, or
    /// `None` when one of them has no compatible sidecar or it is unreadable.
    async fn ordered_prefix_sidecars(
        &self,
        label: &str,
        property: &str,
    ) -> Result<Option<OrderedSidecars<'_>>> {
        let node_ssts: Vec<usize> = self
            .manifest
            .index
            .node_descriptors()
            .into_iter()
            .filter(|idx| node_sst_can_contain_label(&self.manifest.manifest, *idx, label))
            .collect();
        let mut unique = Vec::new();
        let mut equality = Vec::new();
        for idx in node_ssts {
            let Some(sidecar) =
                string_property_sidecar(&self.manifest.manifest.ssts[idx], label, property)
            else {
                return Ok(None);
            };
            match sidecar {
                StringPropertySidecar::Unique(descriptor) => {
                    let absolute = format!(
                        "{}/{}",
                        self.paths.namespace_prefix().as_ref(),
                        descriptor.path
                    );
                    match self.fetch_unique_property_sidecar(&absolute).await {
                        Ok(sidecar) => unique.push((idx, sidecar)),
                        Err(error) if optional_accelerator_fallback(&error) => {
                            tracing::warn!(
                                path = %descriptor.path,
                                error = %error,
                                "legacy ordered-property accelerator unavailable; falling back to exact scan"
                            );
                            return Ok(None);
                        }
                        Err(error) => return Err(error),
                    }
                }
                StringPropertySidecar::Equality(descriptor) => equality.push((idx, descriptor)),
            }
        }
        // The committed/staged memtable claimant cache uses ScalarV1 keys but
        // is a HashMap (point-lookup optimised). Sort only that bounded delta
        // into a BTreeMap so it can participate in each widening attempt.
        let claimants = self.memtable_property_claimants(label, property)?;
        let memtable = if claimants.is_empty() {
            None
        } else {
            let sorted: EqualityPropertySidecar = claimants
                .iter()
                .map(|(key, ids)| (key.clone(), ids.iter().map(|id| *id.as_bytes()).collect()))
                .collect();
            Some(Arc::new(sorted))
        };
        Ok(Some(OrderedSidecars {
            unique,
            equality,
            memtable,
        }))
    }

    /// Open one merge pass reading at least `prefix_target` postings from
    /// every range-readable sidecar. `None` when a sidecar became unreadable.
    /// The flag is set when a truncated read produced no cursor, so its first
    /// real posting is unknown and may precede every visible source.
    async fn ordered_prefix_pass_sources(
        &self,
        sidecars: &OrderedSidecars<'_>,
        prefix_target: usize,
        lower: Option<&str>,
    ) -> Result<Option<(Vec<PassSource>, bool)>> {
        let mut sources = Vec::with_capacity(sidecars.unique.len() + sidecars.equality.len() + 1);
        let mut truncated_source_without_cursor = false;
        for (idx, sidecar) in &sidecars.unique {
            let cursor = match lower {
                Some(lower) => OrderedStringPostingCursor::new_unique_from(sidecar.clone(), lower),
                None => OrderedStringPostingCursor::new_unique(sidecar.clone()),
            };
            if let Some(cursor) = cursor {
                sources.push(PassSource {
                    cursor,
                    sst: Some(*idx),
                    tagged: false,
                });
            }
        }
        for (idx, sidecar) in &sidecars.equality {
            let absolute = format!(
                "{}/{}",
                self.paths.namespace_prefix().as_ref(),
                sidecar.path
            );
            let prefix = match lower {
                Some(lower) => {
                    self.fetch_equality_sidecar_from(sidecar, &absolute, lower, prefix_target)
                        .await
                }
                None => {
                    self.fetch_equality_property_sidecar_prefix(sidecar, &absolute, prefix_target)
                        .await
                }
            };
            let (map, truncated) = match prefix {
                Ok(prefix) => prefix,
                Err(error) if optional_accelerator_fallback(&error) => {
                    tracing::warn!(
                        path = %sidecar.path,
                        error = %error,
                        "ordered-property accelerator unavailable; falling back to exact scan"
                    );
                    return Ok(None);
                }
                Err(error) => return Err(error),
            };
            let cursor = match lower {
                Some(lower) => OrderedStringPostingCursor::new_equality_from(map, truncated, lower),
                None => {
                    OrderedStringPostingCursor::new_equality(map, sidecar.key_encoding, truncated)
                }
            };
            if let Some(cursor) = cursor {
                sources.push(PassSource {
                    cursor,
                    sst: Some(*idx),
                    tagged: sidecar.key_encoding == EqualityKeyEncoding::ScalarV1,
                });
            } else {
                // A malformed/legacy map may contain only empty posting
                // lists. If the range read stopped there, its first real
                // tuple is unknown and can precede every visible source.
                truncated_source_without_cursor |= truncated;
            }
        }
        if let Some(sorted) = &sidecars.memtable {
            let cursor = match lower {
                Some(lower) => {
                    OrderedStringPostingCursor::new_equality_from(sorted.clone(), false, lower)
                }
                None => OrderedStringPostingCursor::new_equality(
                    sorted.clone(),
                    EqualityKeyEncoding::ScalarV1,
                    false,
                ),
            };
            if let Some(cursor) = cursor {
                sources.push(PassSource {
                    cursor,
                    sst: None,
                    tagged: true,
                });
            }
        }
        Ok(Some((sources, truncated_source_without_cursor)))
    }

    /// Whether every SST in scope can prove label membership without a
    /// hydration (a label-scoped SST, or a complete paged label sidecar).
    fn ordered_prefix_light_capable(&self, label: &str, sidecars: &OrderedSidecars<'_>) -> bool {
        let ssts = &self.manifest.manifest.ssts;
        sidecars.sst_indices().all(|idx| {
            let desc = &ssts[idx];
            (!desc.scope.is_empty() && desc.scope == label)
                || desc.label_index.as_ref().is_some_and(|index| {
                    index.format == PropertyIndexFormat::PagedV1
                        && !index.per_label_counts.is_empty()
                })
        })
    }

    /// Hydrate `ids` for confirmation only: the views are compared and
    /// dropped by the caller, so they are not charged to the query's
    /// retained-memory account.
    async fn ordered_prefix_hydrate(
        &self,
        label: &str,
        ids: &[NodeId],
    ) -> Result<Vec<Option<NodeView>>> {
        let chunk = batch_lookup_chunk_size();
        let mut out = Vec::with_capacity(ids.len());
        for slice in ids.chunks(chunk) {
            crate::cancel::check()?;
            out.extend(self.batch_lookup_nodes_chunk(label, slice).await?.0);
        }
        Ok(out)
    }

    /// Prove what metadata can prove in `window` (see the module docs).
    /// Candidates left undecided must be hydrated. Returns how many were
    /// proven.
    async fn ordered_prefix_light_decide(
        &self,
        label: &str,
        window: &mut [Candidate],
        disjoint: bool,
    ) -> Result<usize> {
        let ssts = &self.manifest.manifest.ssts;
        let mut by_source: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (position, candidate) in window.iter().enumerate() {
            if candidate.state.is_some() {
                continue;
            }
            // A memtable claimant is the newest version, but its claimant
            // entry is a cache; hydrating it reads only memory.
            let Some(source) = candidate.sst else {
                continue;
            };
            if candidate.tagged && scalar_key_may_be_tagged(&candidate.value) {
                continue;
            }
            if !disjoint && self.node_mem_entry(candidate.id).is_some() {
                continue;
            }
            by_source.entry(source).or_default().push(position);
        }
        if by_source.is_empty() {
            return Ok(0);
        }
        if !disjoint {
            // Every other node SST that may hold a NEWER version of the id.
            let others: Vec<usize> = self
                .manifest
                .index
                .node_descriptors()
                .into_iter()
                .filter(|idx| ssts[*idx].row_count > 0)
                .collect();
            let mut probes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (&source, positions) in &by_source {
                let source_min_lsn = ssts[source].min_lsn;
                for &position in positions {
                    let id = *window[position].id.as_bytes();
                    for &other in &others {
                        let desc = &ssts[other];
                        if other != source
                            && desc.min_key <= id
                            && id <= desc.max_key
                            && desc.max_lsn > source_min_lsn
                        {
                            probes.entry(other).or_default().push(position);
                        }
                    }
                }
            }
            let mut blocked: HashSet<usize> = HashSet::new();
            for (other, mut positions) in probes {
                positions.retain(|position| !blocked.contains(position));
                if positions.is_empty() {
                    continue;
                }
                let desc = &ssts[other];
                if let Some(bloom) = self.bloom_filter(desc).await? {
                    positions.retain(|position| bloom.contains(window[*position].id.as_bytes()));
                }
                if positions.is_empty() {
                    continue;
                }
                let ids: Vec<[u8; 16]> = positions
                    .iter()
                    .map(|position| *window[*position].id.as_bytes())
                    .collect();
                match self.node_locator_presence(desc, &ids).await? {
                    Some(present) => blocked.extend(
                        positions
                            .into_iter()
                            .filter(|position| present.contains(window[*position].id.as_bytes())),
                    ),
                    None => blocked.extend(positions),
                }
            }
            if !blocked.is_empty() {
                for positions in by_source.values_mut() {
                    positions.retain(|position| !blocked.contains(position));
                }
            }
        }
        let label_id = self
            .manifest
            .manifest
            .label_dict
            .id(label)
            .map(|id| id.get());
        let mut proven = 0usize;
        for (source, positions) in by_source {
            if positions.is_empty() {
                continue;
            }
            let desc = &ssts[source];
            if !desc.scope.is_empty() {
                // Label-scoped legacy SST: only ever in scope for its label.
                if desc.scope == label {
                    for position in &positions {
                        window[*position].state = Some(true);
                    }
                    proven += positions.len();
                }
                continue;
            }
            let Some(label_id) = label_id else {
                continue;
            };
            let Some(membership) = self.label_membership_source(desc).await? else {
                continue;
            };
            let ids: Vec<[u8; 16]> = positions
                .iter()
                .map(|position| *window[*position].id.as_bytes())
                .collect();
            let Some(matches) = self
                .probe_label_membership(desc, &membership, label_id, &ids)
                .await?
            else {
                continue;
            };
            for (position, member) in positions.iter().zip(matches) {
                window[*position].state = Some(member);
            }
            proven += positions.len();
        }
        Ok(proven)
    }

    /// The light / non-retaining hydrating merge (3.6).
    #[allow(clippy::too_many_arguments)]
    async fn ordered_prefix_proven(
        &self,
        label: &str,
        property: &str,
        range: Option<&OrderedKeyRange>,
        limit: usize,
        sidecars: &OrderedSidecars<'_>,
        light: bool,
    ) -> Result<Option<Vec<(String, NodeId)>>> {
        // One physical version per id and no memtable: no posting can appear
        // twice and none can be stale, so nothing needs remembering.
        let disjoint = self.disjoint_node_descriptors().is_some() && sidecars.memtable.is_none();
        let budget = light.then(|| {
            let population =
                usize::try_from(self.label_population_estimate(label)).unwrap_or(usize::MAX);
            (population / 8).max(MIN_ORDERED_PREFIX_HYDRATIONS)
        });
        if let Some(budget) = budget {
            if limit > budget && !self.ordered_prefix_light_capable(label, sidecars) {
                record_ordered(OrderedPrefixRoute::CostDeclined, 1);
                return Ok(None);
            }
        }
        let remember = !(light && disjoint);
        // (value, id) -> (last pass that merged it, proof).
        let mut memo: HashMap<(String, NodeId), (u32, Option<bool>)> = HashMap::new();
        let mut pass = 0u32;
        let mut hydrated = 0usize;
        let mut prefix_target = limit;
        loop {
            pass = pass.wrapping_add(1);
            let Some((mut sources, truncated_source_without_cursor)) = self
                .ordered_prefix_pass_sources(
                    sidecars,
                    prefix_target,
                    range.and_then(|range| range.lower.as_ref().map(|(lower, _)| lower.as_str())),
                )
                .await?
            else {
                return Ok(None);
            };
            let mut out: Vec<(String, NodeId)> =
                Vec::with_capacity(ordered_prefix_initial_capacity(limit));
            let mut confirmed_cutoff: Option<(String, NodeId)> = None;
            // The merge reached a value past the range's upper bound: every
            // later posting of every source is past it too.
            let mut past_upper = false;
            while out.len() < limit && !past_upper {
                crate::cancel::check()?;
                let batch_target = CONFIRM_BATCH.min(limit - out.len());
                let mut window: Vec<Candidate> = Vec::with_capacity(batch_target);
                while window.len() < batch_target {
                    let next = sources
                        .iter()
                        .enumerate()
                        .filter_map(|(source, input)| {
                            input
                                .cursor
                                .current()
                                .map(|(value, id)| (source, value, id))
                        })
                        .min_by(|(_, av, aid), (_, bv, bid)| av.cmp(bv).then(aid.cmp(bid)))
                        .map(|(source, value, id)| (source, value.to_string(), id));
                    let Some((source, value, id)) = next else {
                        break;
                    };
                    if let Some(range) = range {
                        if range.past_upper(&value) {
                            past_upper = true;
                            break;
                        }
                        if range.below_lower(&value) {
                            // The excluded boundary of a strict `>`.
                            sources[source].cursor.advance();
                            continue;
                        }
                    }
                    sources[source].cursor.advance();
                    let known = if remember {
                        match memo.entry((value.clone(), id)) {
                            std::collections::hash_map::Entry::Occupied(mut entry) => {
                                if entry.get().0 == pass {
                                    // The same posting from another source.
                                    continue;
                                }
                                entry.get_mut().0 = pass;
                                entry.get().1
                            }
                            std::collections::hash_map::Entry::Vacant(entry) => {
                                entry.insert((pass, None));
                                None
                            }
                        }
                    } else {
                        None
                    };
                    self.telemetry(|t| t.record_ordered_prefix_candidate_iterated());
                    window.push(Candidate {
                        value,
                        id,
                        sst: sources[source].sst,
                        tagged: sources[source].tagged,
                        state: known,
                    });
                }
                if window.is_empty() {
                    break;
                }
                if light {
                    let proven = self
                        .ordered_prefix_light_decide(label, &mut window, disjoint)
                        .await?;
                    if proven > 0 {
                        self.telemetry(|t| t.record_ordered_prefix_light_confirmations(proven));
                        record_ordered(OrderedPrefixRoute::Light, proven);
                    }
                }
                let undecided: Vec<usize> = window
                    .iter()
                    .enumerate()
                    .filter(|(_, candidate)| candidate.state.is_none())
                    .map(|(position, _)| position)
                    .collect();
                if !undecided.is_empty() {
                    hydrated = hydrated.saturating_add(undecided.len());
                    if budget.is_some_and(|budget| hydrated > budget) {
                        record_ordered(OrderedPrefixRoute::CostDeclined, 1);
                        return Ok(None);
                    }
                    self.telemetry(|t| {
                        t.record_ordered_prefix_confirmation_candidates(undecided.len())
                    });
                    record_ordered(OrderedPrefixRoute::Hydrated, undecided.len());
                    let ids: Vec<NodeId> = undecided
                        .iter()
                        .map(|position| window[*position].id)
                        .collect();
                    let views = self.ordered_prefix_hydrate(label, &ids).await?;
                    for (position, view) in undecided.into_iter().zip(views) {
                        let candidate = &mut window[position];
                        candidate.state = Some(view.as_ref().is_some_and(|view| {
                            matches!(
                                view.properties.get(property),
                                Some(Value::Str(current)) if *current == candidate.value
                            )
                        }));
                    }
                }
                for candidate in window {
                    let live = candidate.state == Some(true);
                    if remember {
                        if let Some(entry) = memo.get_mut(&(candidate.value.clone(), candidate.id))
                        {
                            entry.1 = candidate.state;
                        }
                    }
                    if live {
                        confirmed_cutoff = Some((candidate.value.clone(), candidate.id));
                        out.push((candidate.value, candidate.id));
                        if out.len() == limit {
                            break;
                        }
                    }
                }
            }

            let any_truncated = truncated_source_without_cursor
                || sources.iter().any(|source| source.cursor.truncated);
            if out.len() == limit {
                let cutoff = confirmed_cutoff
                    .as_ref()
                    .expect("a full ordered prefix has a confirmed cutoff");
                // A truncated source needs another range only when its first
                // unread tuple could sort before the Kth confirmed result.
                let must_widen = truncated_source_without_cursor
                    || sources
                        .iter()
                        .any(|source| source.cursor.unread_may_precede(cutoff));
                if !must_widen {
                    return Ok(Some(out));
                }
            }
            // A short keyset page is complete unless a source may still hold
            // unread postings inside the range: one whose loaded part is
            // exhausted (a source still showing a tuple shows one past the
            // upper bound, or the merge would have taken it).
            let short_needs_more = truncated_source_without_cursor
                || sources
                    .iter()
                    .any(|source| source.cursor.truncated && source.cursor.current().is_none());
            if range.is_some() && out.len() < limit && !short_needs_more {
                return Ok(Some(out));
            }
            if any_truncated {
                let widened = prefix_target.saturating_mul(4);
                if widened > prefix_target {
                    prefix_target = widened;
                    self.telemetry(|t| t.record_ordered_prefix_widening());
                    continue;
                }
            }
            // Every indexed non-null value was exhausted (or usize saturated)
            // before K live rows were proven. The ordinary scan must account
            // for NULL/missing values and remains the exact fallback.
            return Ok(None);
        }
    }

    /// [`Snapshot::fetch_equality_property_sidecar_prefix`] entered at the
    /// first key `>= lower`: a paged sidecar is read from the leaf holding
    /// `lower`; a whole-object sidecar is read whole (the cursor then starts
    /// at `lower`).
    async fn fetch_equality_sidecar_from(
        &self,
        descriptor: &EqualityIndexDescriptor,
        absolute: &str,
        lower: &str,
        min_postings: usize,
    ) -> Result<(Arc<EqualityPropertySidecar>, bool)> {
        let paged_path = match &descriptor.paged {
            Some(paged) => Some((
                format!("{}/{}", self.paths.namespace_prefix().as_ref(), paged.path),
                paged.size_bytes,
            )),
            None if descriptor.format == PropertyIndexFormat::PagedV1 => {
                Some((absolute.to_string(), descriptor.size_bytes))
            }
            None => None,
        };
        if let Some((path, size)) = paged_path {
            let read = match self.pinned_sidecar_source(&path, Some(size)).await {
                Ok(source) => {
                    crate::sst::paged_index::equality_prefix_from_key_source(
                        &source,
                        lower.as_bytes(),
                        min_postings,
                    )
                    .await
                }
                Err(error) => Err(error),
            };
            match read {
                Ok((map, stats)) if stats.index_entries == descriptor.distinct_values => {
                    self.telemetry(|t| t.record_ordered_prefix_index_bytes_read(stats.bytes_read));
                    return Ok((Arc::new(map), stats.values_truncated));
                }
                Ok(_) => {
                    // A stale or partial paged object: let the whole-object
                    // path decide, exactly as the unbounded prefix does.
                }
                Err(error) if optional_accelerator_fallback(&error) => {}
                Err(error) => return Err(error),
            }
        }
        self.fetch_equality_property_sidecar_prefix(descriptor, absolute, usize::MAX)
            .await
    }

    /// The 3.5.4 merge, kept verbatim behind [`OrderedPrefixMode::Legacy`].
    async fn ordered_prefix_legacy(
        &self,
        label: &str,
        property: &str,
        limit: usize,
        sidecars: &OrderedSidecars<'_>,
    ) -> Result<Option<Vec<(String, NodeId)>>> {
        // Equality sidecars are global to the id-primary node SST. The first K
        // values can therefore all belong to another label. Geometrically
        // widen the range-readable prefix until K requested-label rows are
        // confirmed or every sidecar is exhausted. Restarting is deliberate:
        // the final pass dominates the geometric series.
        let mut prefix_target = limit;
        loop {
            let Some((mut sources, truncated_source_without_cursor)) = self
                .ordered_prefix_pass_sources(sidecars, prefix_target, None)
                .await?
            else {
                return Ok(None);
            };
            let mut out: Vec<(String, NodeId)> =
                Vec::with_capacity(ordered_prefix_initial_capacity(limit));
            let mut seen: HashSet<(String, NodeId)> = HashSet::new();
            let mut confirmed_cutoff: Option<(String, NodeId)> = None;
            while out.len() < limit {
                crate::cancel::check()?;
                let batch_target = CONFIRM_BATCH.min(limit - out.len());
                let mut pending: Vec<(String, NodeId)> = Vec::with_capacity(batch_target);
                while pending.len() < batch_target {
                    let next = sources
                        .iter()
                        .enumerate()
                        .filter_map(|(source, input)| {
                            input
                                .cursor
                                .current()
                                .map(|(value, id)| (source, value.to_string(), id))
                        })
                        .min_by(|(_, av, aid), (_, bv, bid)| av.cmp(bv).then(aid.cmp(bid)));
                    let Some((source, value, id)) = next else {
                        break;
                    };
                    sources[source].cursor.advance();
                    if seen.insert((value.clone(), id)) {
                        self.telemetry(|t| t.record_ordered_prefix_candidate_iterated());
                        pending.push((value, id));
                    }
                }
                if pending.is_empty() {
                    break;
                }
                self.telemetry(|t| t.record_ordered_prefix_confirmation_candidates(pending.len()));
                record_ordered(OrderedPrefixRoute::Hydrated, pending.len());
                let ids: Vec<NodeId> = pending.iter().map(|(_, id)| *id).collect();
                let views = self.batch_lookup_nodes(label, &ids).await?;
                for ((value, id), view) in pending.into_iter().zip(views) {
                    if view.as_ref().is_some_and(|view| {
                        matches!(view.properties.get(property), Some(Value::Str(current)) if current == &value)
                    }) {
                        confirmed_cutoff = Some((value.clone(), id));
                        out.push((value, id));
                        if out.len() == limit {
                            break;
                        }
                    }
                }
            }

            let any_truncated = truncated_source_without_cursor
                || sources.iter().any(|source| source.cursor.truncated);
            if out.len() == limit {
                let cutoff = confirmed_cutoff
                    .as_ref()
                    .expect("a full ordered prefix has a confirmed cutoff");
                let must_widen = truncated_source_without_cursor
                    || sources
                        .iter()
                        .any(|source| source.cursor.unread_may_precede(cutoff));
                if !must_widen {
                    return Ok(Some(out));
                }
            }
            if any_truncated {
                let widened = prefix_target.saturating_mul(4);
                if widened > prefix_target {
                    prefix_target = widened;
                    self.telemetry(|t| t.record_ordered_prefix_widening());
                    continue;
                }
            }
            return Ok(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tagged_scalar_keys_are_recognised() {
        for key in [
            "b:0",
            "b:1",
            "n:0123456789abcdef",
            "t:fedcba9876543210",
            "d:0000ffff",
            "x:",
            "x:00ff",
        ] {
            assert!(scalar_key_may_be_tagged(key), "{key}");
        }
        for key in [
            "",
            "b",
            "b:2",
            "b:10",
            "n:0123",
            "n:0123456789ABCDEF",
            "d:0000fff",
            "x:0",
            "doc-0000001",
            "a:1",
            "n:0123456789abcdefg",
        ] {
            assert!(!scalar_key_may_be_tagged(key), "{key}");
        }
    }

    #[test]
    fn mode_parses_with_light_default() {
        assert_eq!(OrderedPrefixMode::parse(None), OrderedPrefixMode::Light);
        assert_eq!(OrderedPrefixMode::parse(Some("")), OrderedPrefixMode::Light);
        assert_eq!(
            OrderedPrefixMode::parse(Some(" Hydrate ")),
            OrderedPrefixMode::Hydrate
        );
        assert_eq!(
            OrderedPrefixMode::parse(Some("legacy")),
            OrderedPrefixMode::Legacy
        );
        assert_eq!(
            OrderedPrefixMode::parse(Some("0")),
            OrderedPrefixMode::Legacy
        );
    }
}

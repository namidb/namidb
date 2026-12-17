//! Relationship-property indexes (`CREATE INDEX FOR ()-[r:T]-() ON (r.p)`).
//!
//! The index reuses the node equality-posting machinery: every forward edge
//! SST of `T` carries one paged equality sidecar per indexed property, listed
//! in the SST's `equality_property_indices` under the reserved name
//! [`descriptor_property`]. A posting key is
//! `encode_equality_property_value(v) ++ "\0" ++ hex(src)` and its posting is
//! the ascending destination ids of the relationships of that source holding
//! `v` (any parallel relationship of the pair counts). Because the scalar
//! encoding is order-preserving, one ranged read answers equality, `IN` and
//! range predicates alike.
//!
//! Sidecars are built wherever a forward edge SST is built (flush and
//! compaction); SSTs written before the index existed are rewritten once by
//! compaction (the DDL backfill). A lookup returns CANDIDATE endpoint pairs
//! — the union of every forward SST's postings and every memtable row of the
//! type — and the caller re-checks the predicate against the current
//! relationships, so a stale posting can only cost a probe, never a row. When
//! any forward SST lacks the sidecar, or the candidates exceed the budget,
//! the lookup declines (`None`) and the caller scans.
//!
//! Format gating: the first relationship index raises the manifest's
//! `min_reader_version` to [`REL_INDEX_MIN_FORMAT`], so a 3.5.5 binary refuses
//! the store instead of compacting the sidecars away under a 3.6 reader.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use object_store::path::Path;
use uuid::Uuid;

use namidb_core::{NodeId, Value};

use crate::error::{Error, Result};
use crate::flush::SidecarPayload;
use crate::manifest::{EqualityIndexDescriptor, SstKind};
use crate::memtable::{MemKey, MemOp};
use crate::paths::NamespacePaths;
use crate::read::Snapshot;
use crate::sst::edges::writer::EdgeRecord;

/// Descriptors and sidecar bodies one SST's relationship indexes produce.
type RelIndexSidecars = (Vec<EqualityIndexDescriptor>, Vec<(Path, SidecarPayload)>);

/// `NAMIDB_REL_INDEX=0` keeps the indexes maintained but stops lookups from
/// using them (every relationship predicate scans, as in 3.5.5).
pub const REL_INDEX_ENV: &str = "NAMIDB_REL_INDEX";
/// `NAMIDB_REL_INDEX_DDL=0` refuses `CREATE INDEX FOR ()-[r:T]-() ON (r.p)`
/// (as 3.5.5 did), so no namespace is raised to [`REL_INDEX_MIN_FORMAT`] by
/// it. Existing relationship indexes keep working.
pub const REL_INDEX_DDL_ENV: &str = "NAMIDB_REL_INDEX_DDL";
/// Most candidate relationships one lookup may return before it declines.
pub const REL_INDEX_MAX_CANDIDATES_ENV: &str = "NAMIDB_REL_INDEX_MAX_CANDIDATES";
const DEFAULT_MAX_CANDIDATES: usize = 200_000;
/// Storage format a namespace with a relationship index requires.
pub const REL_INDEX_MIN_FORMAT: u32 = 3;
/// Prefix of the sidecar descriptor name, so a relationship index can never
/// be mistaken for a node property sidecar of the same name.
const DESCRIPTOR_PREFIX: &str = "__namidb_rel:";
/// Leaf pages one probe may walk per SST.
const MAX_LEAF_PAGES: usize = 4_096;

static LOOKUPS_SERVED: AtomicU64 = AtomicU64::new(0);
static LOOKUPS_DECLINED: AtomicU64 = AtomicU64::new(0);
static SIDECARS_BUILT: AtomicU64 = AtomicU64::new(0);

/// `(lookups served, lookups declined, sidecars built)` since start.
pub fn stats() -> (u64, u64, u64) {
    (
        LOOKUPS_SERVED.load(Ordering::Relaxed),
        LOOKUPS_DECLINED.load(Ordering::Relaxed),
        SIDECARS_BUILT.load(Ordering::Relaxed),
    )
}

/// Whether lookups may use relationship indexes.
pub fn enabled() -> bool {
    !crate::background::env_flag_off(REL_INDEX_ENV)
}

/// Whether relationship-index DDL is accepted.
pub fn ddl_enabled() -> bool {
    !crate::background::env_flag_off(REL_INDEX_DDL_ENV)
}

/// Widest posting key one paged sidecar page holds. A relationship whose
/// value encodes wider is left out of the sidecar, which is then marked
/// incomplete (FMT-1).
const MAX_POSTING_KEY_LEN: usize = crate::sst::paged_index::MAX_EQUALITY_KEY_LEN;

fn max_candidates() -> usize {
    std::env::var(REL_INDEX_MAX_CANDIDATES_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(DEFAULT_MAX_CANDIDATES)
}

/// Sidecar descriptor name for relationship property `property`.
pub fn descriptor_property(property: &str) -> String {
    format!("{DESCRIPTOR_PREFIX}{property}")
}

/// Whether a sidecar descriptor name is a relationship index's
/// ([`descriptor_property`]).
pub fn is_descriptor_property(name: &str) -> bool {
    name.starts_with(DESCRIPTOR_PREFIX)
}

/// Default index name, mirroring the node form.
pub fn default_name(edge_type: &str, property: &str) -> String {
    format!("index_rel_{edge_type}_{property}")
}

/// One inclusive byte range of posting keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelKeyRange {
    pub start: Vec<u8>,
    pub end: Vec<u8>,
}

impl RelKeyRange {
    fn contains(&self, key: &[u8]) -> bool {
        key >= self.start.as_slice() && key <= self.end.as_slice()
    }
}

/// Keys of every relationship whose property equals `value`, or `None` when
/// the value has no index encoding (NULL, lists, maps, vectors).
pub fn equality_range(value: &Value) -> Option<RelKeyRange> {
    let encoded = crate::cache::encode_equality_property_value(value)?;
    let mut start = encoded.into_bytes();
    start.push(0);
    let mut end = start.clone();
    *end.last_mut().expect("pushed above") = 1;
    Some(RelKeyRange { start, end })
}

/// Keys of every relationship whose property lies between `lower` and
/// `upper` (both inclusive; strictness is re-checked by the caller). At
/// least one bound is required; both must share an encoding family.
pub fn bounds_range(lower: Option<&Value>, upper: Option<&Value>) -> Option<RelKeyRange> {
    let lo = lower.map(crate::cache::encode_equality_property_value);
    let hi = upper.map(crate::cache::encode_equality_property_value);
    let (lo, hi) = match (lo, hi) {
        (Some(None), _) | (_, Some(None)) | (None, None) => return None,
        (lo, hi) => (lo.flatten(), hi.flatten()),
    };
    let family = |encoded: &str| -> &'static str {
        match encoded.get(..2) {
            Some("n:") => "n:",
            Some("d:") => "d:",
            Some("t:") => "t:",
            Some("b:") => "b:",
            Some("x:") => "x:",
            _ => "",
        }
    };
    let tagged = |value: Option<&Value>| {
        matches!(
            value,
            Some(
                Value::I64(_)
                    | Value::F64(_)
                    | Value::Date(_)
                    | Value::DateTime(_)
                    | Value::Bool(_)
                    | Value::Bytes(_)
            )
        )
    };
    let tag = match (&lo, &hi) {
        (Some(lo), _) if tagged(lower) => family(lo),
        (_, Some(hi)) if tagged(upper) => family(hi),
        _ => "",
    };
    let start = match lo {
        Some(lo) => lo.into_bytes(),
        None => tag.as_bytes().to_vec(),
    };
    let end = match hi {
        Some(hi) => {
            let mut end = hi.into_bytes();
            end.push(1);
            end
        }
        None if tag.is_empty() => vec![0xff],
        None => {
            let mut end = tag.as_bytes().to_vec();
            end.push(0x7f);
            end
        }
    };
    (start <= end).then_some(RelKeyRange { start, end })
}

fn posting_key(encoded: &str, src: &[u8; 16]) -> Vec<u8> {
    let mut key = Vec::with_capacity(encoded.len() + 33);
    key.extend_from_slice(encoded.as_bytes());
    key.push(0);
    for byte in src {
        key.extend_from_slice(format!("{byte:02x}").as_bytes());
    }
    key
}

fn src_from_key(key: &[u8]) -> Option<[u8; 16]> {
    let hex = key.get(key.len().checked_sub(32)?..)?;
    if key.len() < 33 || key[key.len() - 33] != 0 {
        return None;
    }
    let mut out = [0_u8; 16];
    for (i, chunk) in hex.chunks(2).enumerate() {
        let text = std::str::from_utf8(chunk).ok()?;
        out[i] = u8::from_str_radix(text, 16).ok()?;
    }
    Some(out)
}

/// Every live relationship property map of one stored row (parallel
/// relationships expanded).
fn row_instances(properties: BTreeMap<String, Value>) -> Result<Vec<BTreeMap<String, Value>>> {
    let row = crate::parallel_edges::ParallelRow::from_properties(properties)?;
    let mut out = Vec::with_capacity(row.len());
    if let Some(primary) = row.primary {
        out.push(primary);
    }
    out.extend(row.extra.into_iter().map(|(_, props)| props));
    Ok(out)
}

/// Streaming harvester for one forward edge SST's relationship-index
/// sidecars. Fed the SST's (winning, non-tombstone) records in any order.
#[derive(Debug)]
pub(crate) struct RelIndexCollector {
    properties: Vec<String>,
    declared: Vec<String>,
    sorter: crate::sst::external_pairs::ExternalPairSorter,
    /// Per property: a value was too wide to index, so the sidecar does not
    /// cover every relationship and lookups must decline on this SST.
    incomplete: Vec<bool>,
}

impl RelIndexCollector {
    /// `None` when `edge_type` has no relationship index in `indexes`.
    pub(crate) fn for_type(
        indexes: &[crate::manifest::RelationshipIndexDescriptor],
        edge_type: &str,
        declared: &[String],
    ) -> Result<Option<Self>> {
        let properties: BTreeSet<String> = indexes
            .iter()
            .filter(|index| index.edge_type == edge_type)
            .map(|index| index.property.clone())
            .collect();
        if properties.is_empty() {
            return Ok(None);
        }
        let properties: Vec<String> = properties.into_iter().collect();
        Ok(Some(Self {
            incomplete: vec![false; properties.len()],
            properties,
            declared: declared.to_vec(),
            sorter: crate::sst::external_pairs::ExternalPairSorter::from_env()?,
        }))
    }

    fn decode(&self, record: &EdgeRecord) -> Result<BTreeMap<String, Value>> {
        let mut out: BTreeMap<String, Value> = match &record.overflow_json {
            Some(json) => crate::flush::json_from_str_deep(json)?,
            None => BTreeMap::new(),
        };
        for (name, encoded) in self.declared.iter().zip(&record.declared_properties) {
            if let Some(encoded) = encoded {
                let value: Value = crate::flush::json_from_str_deep(encoded)?;
                out.insert(name.clone(), value);
            }
        }
        Ok(out)
    }

    pub(crate) fn observe(&mut self, record: &EdgeRecord) -> Result<()> {
        if record.tombstone {
            return Ok(());
        }
        let instances = row_instances(self.decode(record)?)?;
        for (ordinal, property) in self.properties.iter().enumerate() {
            for instance in &instances {
                if let Some(encoded) = instance
                    .get(property)
                    .and_then(crate::cache::encode_equality_property_value)
                {
                    let key = posting_key(&encoded, &record.key_id);
                    if key.len() > MAX_POSTING_KEY_LEN {
                        // Not pageable (and possibly over the scratch wire
                        // limit): leave it out rather than fail the build.
                        self.incomplete[ordinal] = true;
                        continue;
                    }
                    self.sorter.push(ordinal as u32, &key, record.partner_id)?;
                }
            }
        }
        Ok(())
    }

    /// One paged sidecar per indexed property, an empty one included: the
    /// descriptor is the coverage marker a lookup needs on every SST.
    pub(crate) fn finish(
        self,
        paths: &NamespacePaths,
        level: u32,
        sst_id: &Uuid,
        edge_type: &str,
    ) -> Result<RelIndexSidecars> {
        let mut sorted = self.sorter.finish()?;
        let mut builders: Vec<_> = self
            .properties
            .iter()
            .map(|_| crate::sst::paged_index::SortedSpooledPagedIndexBuilder::equality())
            .collect();
        let mut legacy: Vec<Option<crate::flush::LegacyMapSpool>> =
            self.properties.iter().map(|_| None).collect();
        let mut distinct = vec![0_u64; self.properties.len()];
        let mut posting: Option<crate::flush::PendingExternalPosting> = None;
        let mut active: Option<(u32, Vec<u8>)> = None;
        let mut last_id: Option<[u8; 16]> = None;
        while let Some(pair) = sorted.next_pair()? {
            if pair.property as usize >= builders.len() {
                return Err(Error::invariant(
                    "relationship-index scratch property ordinal is out of range",
                ));
            }
            let same = active
                .as_ref()
                .is_some_and(|(property, key)| *property == pair.property && *key == pair.key);
            if !same {
                if let Some(done) = posting.take() {
                    crate::flush::finish_external_posting(
                        done,
                        &mut builders,
                        &mut distinct,
                        &mut legacy,
                    )?;
                }
                posting = Some(crate::flush::PendingExternalPosting::new(
                    pair.property,
                    pair.key.clone(),
                )?);
                active = Some((pair.property, pair.key));
                last_id = None;
            }
            // Two parallel relationships of one pair holding the same value
            // share one posting entry.
            if last_id == Some(pair.id) {
                continue;
            }
            last_id = Some(pair.id);
            posting
                .as_mut()
                .expect("posting opened above")
                .push(pair.id)?;
        }
        if let Some(done) = posting {
            crate::flush::finish_external_posting(done, &mut builders, &mut distinct, &mut legacy)?;
        }

        let mut descriptors = Vec::new();
        let mut bodies = Vec::new();
        for (((property, builder), distinct_values), incomplete) in self
            .properties
            .into_iter()
            .zip(builders)
            .zip(distinct)
            .zip(self.incomplete)
        {
            // Every SST gets a descriptor (the coverage marker): one without
            // it would make compaction rewrite the whole bucket on every pass
            // (FMT-1). A sidecar missing a relationship is published empty or
            // partial and marked incomplete; lookups decline on it.
            let (builder, complete, distinct_values) = if builder.declined() {
                (
                    crate::sst::paged_index::SortedSpooledPagedIndexBuilder::equality(),
                    false,
                    0,
                )
            } else {
                (builder, !incomplete, distinct_values)
            };
            let upload = builder.finish()?;
            let file_name = format!(
                "{}-{}-{}.rixidx_{}.pidx",
                crate::flush::uuid_path_id(sst_id),
                crate::sst::edges::EdgeDirection::Forward.path_tag(),
                edge_type,
                property,
            );
            let path = paths.sst_object(level, &file_name);
            descriptors.push(EqualityIndexDescriptor {
                property: descriptor_property(&property),
                path: crate::flush::relative_sst_path(level, &file_name),
                size_bytes: upload.size_bytes(),
                distinct_values,
                key_encoding: crate::manifest::EqualityKeyEncoding::ScalarV1,
                mixed_type_complete: complete,
                numeric_complete: complete,
                format: crate::manifest::PropertyIndexFormat::PagedV1,
                paged: None,
                paged_build_unsupported: false,
            });
            bodies.push((path, SidecarPayload::Paged(upload)));
            SIDECARS_BUILT.fetch_add(1, Ordering::Relaxed);
        }
        Ok((descriptors, bodies))
    }
}

/// Whether forward edge SST `desc` lacks a sidecar some index of its type
/// requires (the compaction backfill trigger).
pub(crate) fn needs_backfill(
    indexes: &[crate::manifest::RelationshipIndexDescriptor],
    desc: &crate::manifest::SstDescriptor,
) -> bool {
    desc.kind == SstKind::EdgesFwd
        && indexes
            .iter()
            .filter(|index| index.edge_type == desc.scope)
            .any(|index| !has_sidecar(desc, &index.property))
}

fn has_sidecar(desc: &crate::manifest::SstDescriptor, property: &str) -> bool {
    let wanted = descriptor_property(property);
    desc.equality_property_indices
        .iter()
        .any(|index| index.property == wanted)
}

/// Fraction of `edge_type`'s forward SSTs that carry the sidecar of the
/// index on `property` (1.0 with no SST): the index serves lookups at 1.0.
pub fn population(manifest: &crate::manifest::Manifest, edge_type: &str, property: &str) -> f64 {
    let ssts: Vec<_> = manifest
        .ssts
        .iter()
        .filter(|desc| desc.kind == SstKind::EdgesFwd && desc.scope == edge_type)
        .collect();
    if ssts.is_empty() {
        return 1.0;
    }
    let covered = ssts
        .iter()
        .filter(|desc| has_sidecar(desc, property))
        .count();
    covered as f64 / ssts.len() as f64
}

impl Snapshot<'_> {
    /// Whether `CREATE INDEX FOR ()-[r:edge_type]-() ON (r.property)` exists.
    pub fn has_relationship_index(&self, edge_type: &str, property: &str) -> bool {
        self.manifest()
            .manifest
            .relationship_index(edge_type, property)
            .is_some()
    }

    /// Candidate `(src, dst)` pairs of `edge_type` whose `property` may lie
    /// in one of `ranges`, deduplicated and ascending. A superset: the caller
    /// re-checks the predicate on the current relationships. `None` when the
    /// index cannot answer (absent, disabled, an SST without its sidecar, an
    /// unreadable sidecar, or more candidates than the budget).
    pub async fn relationship_index_candidates(
        &self,
        edge_type: &str,
        property: &str,
        ranges: &[RelKeyRange],
    ) -> Result<Option<Vec<(NodeId, NodeId)>>> {
        let declined = || {
            LOOKUPS_DECLINED.fetch_add(1, Ordering::Relaxed);
            Ok(None)
        };
        if !enabled() || ranges.is_empty() || !self.has_relationship_index(edge_type, property) {
            return declined();
        }
        let budget = max_candidates();
        let wanted = descriptor_property(property);
        let mut pairs: BTreeSet<(NodeId, NodeId)> = BTreeSet::new();
        let manifest = &self.manifest().manifest;
        for &idx in self
            .manifest()
            .index
            .scope_descriptors(SstKind::EdgesFwd, edge_type)
        {
            let desc = &manifest.ssts[idx];
            let Some(sidecar) = desc
                .equality_property_indices
                .iter()
                .find(|index| index.property == wanted)
            else {
                return declined();
            };
            if !sidecar.mixed_type_complete || sidecar.paged_build_unsupported {
                // A relationship value was too wide to index (FMT-1).
                return declined();
            }
            let absolute = self.absolute_object_path(&sidecar.path);
            let source = match self
                .pinned_sidecar_source(&absolute, Some(sidecar.size_bytes))
                .await
            {
                Ok(source) => source,
                Err(error) if crate::read::optional_accelerator_fallback(&error) => {
                    return declined();
                }
                Err(error) => return Err(error),
            };
            for range in ranges {
                let remaining = budget.saturating_sub(pairs.len()).saturating_add(1);
                let page = match crate::sst::paged_index::equality_range_from_source(
                    &source,
                    &range.start,
                    &range.end,
                    remaining,
                    MAX_LEAF_PAGES,
                )
                .await
                {
                    Ok(page) => page,
                    Err(error) if crate::read::optional_accelerator_fallback(&error) => {
                        return declined();
                    }
                    Err(error) => return Err(error),
                };
                if page.more_in_range || page.stats.index_entries != sidecar.distinct_values {
                    return declined();
                }
                for (key, dsts) in page.postings {
                    let Some(src) = src_from_key(key.as_bytes()) else {
                        return Err(Error::invariant(
                            "relationship-index posting key has no source id",
                        ));
                    };
                    let src = NodeId::from_uuid(Uuid::from_bytes(src));
                    for dst in dsts {
                        pairs.insert((src, NodeId::from_uuid(Uuid::from_bytes(dst))));
                    }
                }
                if pairs.len() > budget {
                    return declined();
                }
            }
        }
        // The memtable and the writer's staged overlay: no sidecar covers
        // them yet. A tombstone needs no entry (the re-check drops the pair).
        for (key, entry) in self.edge_mem_entries_for_type(edge_type) {
            let MemKey::Edge { src, dst, .. } = key else {
                continue;
            };
            let MemOp::Upsert(payload) = &entry.op else {
                continue;
            };
            let record = crate::flush::EdgeWriteRecord::decode(payload)?;
            let hit = row_instances(record.properties)?.iter().any(|instance| {
                instance
                    .get(property)
                    .and_then(crate::cache::encode_equality_property_value)
                    .is_some_and(|encoded| {
                        let key = posting_key(&encoded, src.as_bytes());
                        ranges.iter().any(|range| range.contains(&key))
                    })
            });
            if hit {
                pairs.insert((*src, *dst));
                if pairs.len() > budget {
                    return declined();
                }
            }
        }
        LOOKUPS_SERVED.fetch_add(1, Ordering::Relaxed);
        Ok(Some(pairs.into_iter().collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posting_keys_round_trip_their_source() {
        let src = [7_u8; 16];
        let key = posting_key("n:8000000000000000", &src);
        assert_eq!(src_from_key(&key), Some(src));
        assert!(equality_range(&Value::I64(0)).unwrap().contains(&key));
        assert!(!equality_range(&Value::I64(1)).unwrap().contains(&key));
    }

    #[test]
    fn numeric_bounds_cover_exactly_their_family() {
        let range = bounds_range(Some(&Value::I64(1)), Some(&Value::I64(3))).unwrap();
        let inside = |v: i64| {
            let encoded = crate::cache::encode_equality_property_value(&Value::I64(v)).unwrap();
            range.contains(&posting_key(&encoded, &[1; 16]))
        };
        assert!(inside(1) && inside(2) && inside(3));
        assert!(!inside(0) && !inside(4));
        let open = bounds_range(Some(&Value::I64(5)), None).unwrap();
        let encoded = crate::cache::encode_equality_property_value(&Value::I64(1 << 40)).unwrap();
        assert!(open.contains(&posting_key(&encoded, &[1; 16])));
        assert!(bounds_range(None, None).is_none());
    }

    #[test]
    fn string_bounds_cover_strings() {
        let range = bounds_range(Some(&Value::Str("b".into())), None).unwrap();
        assert!(range.contains(&posting_key("c", &[0; 16])));
        assert!(!range.contains(&posting_key("a", &[0; 16])));
    }
}

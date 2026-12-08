//! 3.6 c-write (stress-4 / FMW-6): point seeds for unique keys of every
//! indexable type.
//!
//! A unique check the writer's index cannot answer used to be seeded from
//! the sidecars only for a single String key; every other key (an integer,
//! a float, a boolean, a date, a composite tuple) populated the whole
//! `(label, property-set)` map with one label scan. In a concurrent-write
//! fork that scan is refused, so a label with an integer unique key never
//! ran optimistically. Here the same exact answer comes from the equality
//! sidecars every flushed node SST carries for a unique property: one
//! batched posting probe per SST, candidates confirmed against their
//! current version, the bounded staged overlay applied on top, and the
//! strict unique-key equality (`I64(1)` and `F64(1.0)` are distinct keys)
//! checked on the confirmed views.
//!
//! Any key the sidecars cannot answer (a legacy SST without a numeric
//! posting, a composite without an indexed member, too many candidates)
//! is left unseeded and the caller falls back exactly as before.
//! `NAMIDB_UNIQUE_POINT_SEED_ANY_TYPE=0` restores the String-only seed.

use std::sync::atomic::AtomicU64;
use std::sync::OnceLock;

use super::pipeline::{MAX_POINT_SEEDS_PER_BATCH, MAX_STAGED_KEYS_FOR_POINT_SEED};
use super::*;
use crate::unique_index::{encode_node_key, encode_probe_key, UniqueKey};

/// `NAMIDB_UNIQUE_POINT_SEED_ANY_TYPE` (default on).
pub fn unique_point_seed_any_type_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_UNIQUE_POINT_SEED_ANY_TYPE"))
}

/// 3.7 o-uniq: `NAMIDB_UNIQUE_STAGED_TRACKING` (default on). A unique map
/// created for a point seed files the key of every staged node row of its
/// label (one walk when it is created while rows are staged, then the
/// staging chokepoints), so later seeds reconcile the staged overlay by one
/// point read per committed candidate instead of walking every staged row,
/// and the staged-size caps that sent a busy writer to a full label scan no
/// longer apply. `0` restores the 3.6 walk and caps.
pub fn unique_staged_tracking_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_UNIQUE_STAGED_TRACKING"))
}

/// 3.7 o-uniq: `NAMIDB_UNIQUE_SCAN_MAX_ROWS` (default 65,536). A unique
/// check on a label that may hold more nodes than this (an upper bound from
/// the manifest and the buffered rows) never populates its map with a full
/// label scan while a point seed can answer it: the per-batch seed count cap
/// does not apply there. Below it, a label scan still populates the complete
/// map after `MAX_POINT_SEEDS_PER_BATCH` seeds, as in 3.6. `0` removes the
/// limit (the 3.6 behaviour on every label).
pub fn unique_scan_max_rows() -> u64 {
    static ROWS: OnceLock<u64> = OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("NAMIDB_UNIQUE_SCAN_MAX_ROWS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .map(|rows| if rows == 0 { u64::MAX } else { rows })
            .unwrap_or(65_536)
    })
}

/// 3.7 o-uniq: `NAMIDB_UNIQUE_SCAN_PROJECTION` (default on). When a unique
/// check must still populate its map with a label scan (no point seed can
/// answer it), the scan reads only the constraint's properties and streams
/// the label where the layout allows, keeping one key per node instead of
/// every node's whole property map. `0` restores the 3.6 full scan.
pub fn unique_scan_projection_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_UNIQUE_SCAN_PROJECTION"))
}

/// Tracking maps created.
static TRACKING_MAPS: AtomicU64 = AtomicU64::new(0);
/// Seeds that ran past a cap because the label is too large to scan.
static LARGE_LABEL_SEEDS: AtomicU64 = AtomicU64::new(0);

/// Label scans that populated a unique map (every writer of the process).
pub(super) static POPULATION_SCANS: AtomicU64 = AtomicU64::new(0);

/// 3.7 o-uniq: label scans that populated a whole unique map because no
/// point seed could answer a check.
pub fn unique_population_scans() -> u64 {
    POPULATION_SCANS.load(Ordering::Relaxed)
}

/// 3.7 o-uniq: `(tracking maps created, seeds past the batch cap on a large
/// label)`.
pub fn unique_staged_tracking_stats() -> (u64, u64) {
    (
        TRACKING_MAPS.load(Ordering::Relaxed),
        LARGE_LABEL_SEEDS.load(Ordering::Relaxed),
    )
}

/// Keys seeded through this path, and lookups that could not answer.
static SEEDED_KEYS: AtomicU64 = AtomicU64::new(0);
static DECLINED: AtomicU64 = AtomicU64::new(0);

/// `(seeded keys, declined lookups)` of the any-type unique point seed.
pub fn unique_point_seed_any_type_stats() -> (u64, u64) {
    (
        SEEDED_KEYS.load(Ordering::Relaxed),
        DECLINED.load(Ordering::Relaxed),
    )
}

/// Tuples one seed call resolves at most (one batched probe per SST).
const MAX_TUPLES_PER_SEED: usize = 8192;
/// A batch prime walks the staged overlay once per chunk of tuples: it is
/// skipped (the per-row checks fall back as before) when the staged rows
/// outnumber the tuples by more than this factor (and this floor).
const MAX_STAGED_PER_TUPLE: usize = 4;
const MIN_STAGED_FOR_PRIME: usize = 4096;
/// Strict variants one tuple may expand to (numeric members double).
const MAX_VARIANTS_PER_TUPLE: usize = 16;
/// Tuples the composite-index route resolves at most (one lookup each).
const MAX_COMPOSITE_TUPLES: usize = 8;
/// 2^53: integers below it convert to and from `f64` exactly.
const MAX_EXACT_INTEGER_F64: f64 = 9_007_199_254_740_992.0;

/// The strict values Cypher equality with `value` can hold: an integer and
/// the float it equals exactly (and the reverse). Larger magnitudes keep
/// only the value itself, which is always correct (the caller probes every
/// variant it needs on its own).
fn strict_variants(value: &Value) -> Vec<Value> {
    match value {
        Value::I64(n) if (*n as f64).abs() < MAX_EXACT_INTEGER_F64 => {
            vec![Value::I64(*n), Value::F64(*n as f64)]
        }
        Value::F64(f) if f.is_finite() && f.fract() == 0.0 && f.abs() < MAX_EXACT_INTEGER_F64 => {
            vec![Value::F64(*f), Value::I64(*f as i64)]
        }
        other => vec![other.clone()],
    }
}

/// Every strict tuple `tuple` can equal, or `None` past the variant cap.
fn tuple_variants(tuple: &[Value]) -> Option<Vec<Vec<Value>>> {
    let mut out: Vec<Vec<Value>> = vec![Vec::with_capacity(tuple.len())];
    for value in tuple {
        let options = strict_variants(value);
        if out.len().checked_mul(options.len())? > MAX_VARIANTS_PER_TUPLE {
            return None;
        }
        let mut next = Vec::with_capacity(out.len() * options.len());
        for prefix in out {
            for option in &options {
                let mut grown = prefix.clone();
                grown.push(option.clone());
                next.push(grown);
            }
        }
        out = next;
    }
    Some(out)
}

impl WriterSession {
    /// 3.7 o-uniq: make sure `(label, names)` has a map that knows every
    /// staged claimant (see [`unique_staged_tracking_enabled`]). Returns
    /// `true` when it has one: a complete map, a tracking map that already
    /// existed, or one created or upgraded here from one walk over the
    /// staged node rows. `false` when tracking is off or the map holds
    /// non-unique postings. A memory-pressure pass may still reset the index
    /// afterwards; [`crate::unique_index::UniqueConstraintIndex::seed_tracked_keys`]
    /// refuses the seed then.
    pub(super) fn ensure_unique_staged_tracking(
        &self,
        label: &str,
        names: &[String],
    ) -> Result<bool> {
        if !unique_staged_tracking_enabled() || label.is_empty() || names.is_empty() {
            return Ok(false);
        }
        if self.unique_index.tracks_staged(label, names) == Some(true) {
            return Ok(true);
        }
        let has_staged_nodes = self.staged_memtable.iter_nodes().next().is_some();
        let mut claims: Vec<(NodeId, UniqueKey)> = Vec::new();
        if has_staged_nodes {
            if let Some(target) = self.label_dict.id(label).map(|id| id.get()) {
                for (key, entry) in self.staged_memtable.iter_nodes() {
                    self.staged_unique_overlay_rows_scanned
                        .fetch_add(1, Ordering::Relaxed);
                    let MemKey::Node { id } = key else {
                        continue;
                    };
                    let MemOp::Upsert(payload) = &entry.op else {
                        continue;
                    };
                    let record = NodeWriteRecord::decode(payload)?;
                    if record.labels.binary_search(&target).is_err() {
                        continue;
                    }
                    if let Some(claim) = encode_node_key(names, &record.properties) {
                        claims.push((*id, claim));
                    }
                }
            }
        }
        TRACKING_MAPS.fetch_add(1, Ordering::Relaxed);
        Ok(self.unique_index.adopt_tracking(
            label,
            names,
            claims,
            has_staged_nodes || self.pending_has_node_mutations(),
        ))
    }

    /// 3.7 o-uniq: whether `label` may hold more nodes than a unique check
    /// should ever load with a label scan ([`unique_scan_max_rows`]).
    pub(super) fn unique_label_too_large_to_scan(&self, label: &str) -> bool {
        let limit = unique_scan_max_rows();
        limit != u64::MAX && self.overlay_snapshot().label_rows_upper_bound(label) > limit
    }

    /// Seed the writer's unique index with the exact holders of `tuples`
    /// (aligned with `names`, which are sorted, as the index keys them),
    /// including their strict numeric variants. Returns `true` when every
    /// requested key was seeded, `false` when nothing or only part was (the
    /// caller then keeps its fallback for the keys still unknown).
    ///
    /// Reads only the equality sidecars and the committed memtable (never a
    /// label scan); the staged overlay, when node mutations are staged, is
    /// walked once.
    pub(super) async fn seed_unique_keys_any(
        &self,
        label: &str,
        names: &[String],
        tuples: &[Vec<Value>],
    ) -> Result<bool> {
        if label.is_empty() || names.is_empty() || tuples.is_empty() {
            return Ok(false);
        }
        if tuples.len() > MAX_TUPLES_PER_SEED {
            let mut all = true;
            for chunk in tuples.chunks(MAX_TUPLES_PER_SEED) {
                all &= Box::pin(self.seed_unique_keys_any(label, names, chunk)).await?;
            }
            return Ok(all);
        }
        // The strict keys to answer, and the tuples to probe for them. A
        // tuple no key can be built for (a null, a list, a NaN, too many
        // variants) is left to the caller's fallback; the others are seeded.
        let mut requested: HashSet<UniqueKey> = HashSet::new();
        let mut probed: Vec<&Vec<Value>> = Vec::with_capacity(tuples.len());
        let mut complete = true;
        'tuples: for tuple in tuples {
            if tuple.len() != names.len() || tuple.iter().any(|v| matches!(v, Value::Null)) {
                complete = false;
                continue;
            }
            let Some(variants) = tuple_variants(tuple) else {
                complete = false;
                continue;
            };
            let mut keys = Vec::with_capacity(variants.len());
            for variant in variants {
                let refs: Vec<&Value> = variant.iter().collect();
                let Some(key) = encode_probe_key(&refs) else {
                    complete = false;
                    continue 'tuples;
                };
                keys.push(key);
            }
            requested.extend(keys);
            probed.push(tuple);
        }
        // 3.7 o-uniq: with a map that knows every staged claimant, the staged
        // overlay costs one point read per committed candidate below.
        let tracking = self.ensure_unique_staged_tracking(label, names)?;
        // Already known keys need nothing.
        requested.retain(|key| self.unique_index.probe(label, names, key, None).is_none());
        if requested.is_empty() {
            return Ok(complete);
        }

        let snapshot = self.snapshot();
        // A unique key has about one holder per strict variant; anything
        // far beyond that is not a unique domain worth seeding point-wise.
        let cap = requested.len().saturating_mul(4).saturating_add(16);
        let found: std::sync::Mutex<Vec<(NodeId, UniqueKey)>> = std::sync::Mutex::new(Vec::new());
        let keep = |view: &NodeView| -> bool {
            match encode_node_key(names, &view.properties) {
                Some(key) if requested.contains(&key) => {
                    found
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push((view.id, key));
                    true
                }
                _ => false,
            }
        };
        let mut answered: Option<Vec<NodeId>> = None;
        for (position, name) in names.iter().enumerate() {
            let mut values: Vec<Value> = Vec::with_capacity(probed.len());
            for tuple in &probed {
                if !values.contains(&tuple[position]) {
                    values.push(tuple[position].clone());
                }
            }
            if let Some(ids) = snapshot
                .indexed_node_ids_by_property_values_capped_where(label, name, &values, cap, &keep)
                .await?
            {
                answered = Some(ids);
                break;
            }
            found
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
        // A composite key whose members carry no single-property index: a
        // declared composite equality index answers a few tuples exactly.
        if answered.is_none() && names.len() >= 2 && probed.len() <= MAX_COMPOSITE_TUPLES {
            answered = self
                .composite_key_holders(&snapshot, label, names, &probed, &keep)
                .await?;
        }
        let Some(ids) = answered else {
            crate::deferred_counters::add(&DECLINED, 1);
            return Ok(false);
        };
        let kept: HashSet<NodeId> = ids.into_iter().collect();
        let mut committed: HashMap<NodeId, UniqueKey> = HashMap::new();
        for (id, key) in found
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            if kept.contains(&id) {
                committed.insert(id, key);
            }
        }

        // The staged overlay: a staged row shadows its committed version
        // (deleted, relabelled or re-keyed) and may claim a key itself.
        let staged = self.pending_has_node_mutations();
        let mut holders: HashMap<UniqueKey, Vec<NodeId>> = HashMap::new();
        if staged && tracking {
            // No staged row claims a key the tracking map does not know, so
            // only the committed candidates need their staged version: a
            // staged row shadows its committed version (deleted, relabelled
            // or re-keyed) and keeps the key only if it still carries it.
            let target = self.label_dict.id(label).map(|id| id.get());
            for (id, key) in std::mem::take(&mut committed) {
                let Some(entry) = self.staged_memtable.get(&MemKey::Node { id }) else {
                    holders.entry(key).or_default().push(id);
                    continue;
                };
                let MemOp::Upsert(payload) = &entry.op else {
                    continue;
                };
                let (Some(target), record) = (target, NodeWriteRecord::decode(payload)?) else {
                    continue;
                };
                if record.labels.binary_search(&target).is_ok()
                    && encode_node_key(names, &record.properties).as_ref() == Some(&key)
                {
                    holders.entry(key).or_default().push(id);
                }
            }
        } else if staged {
            let target = self.label_dict.id(label).map(|id| id.get());
            let mut staged_claims: Vec<(NodeId, UniqueKey)> = Vec::new();
            for (key, entry) in self.staged_memtable.iter_nodes() {
                self.staged_unique_overlay_rows_scanned
                    .fetch_add(1, Ordering::Relaxed);
                let MemKey::Node { id } = key else {
                    continue;
                };
                committed.remove(id);
                let MemOp::Upsert(payload) = &entry.op else {
                    continue;
                };
                let Some(target) = target else {
                    continue;
                };
                let record = NodeWriteRecord::decode(payload)?;
                if record.labels.binary_search(&target).is_err() {
                    continue;
                }
                if let Some(claim) = encode_node_key(names, &record.properties) {
                    if requested.contains(&claim) {
                        staged_claims.push((*id, claim));
                    }
                }
            }
            for (id, claim) in staged_claims {
                holders.entry(claim).or_default().push(id);
            }
        }
        for (id, key) in committed {
            holders.entry(key).or_default().push(id);
        }

        // Seed one exact answer per key. A key with several holders (data
        // that predates its constraint) is left to the population scan,
        // which records every holder.
        let mut entries: Vec<(UniqueKey, Option<NodeId>)> = Vec::with_capacity(requested.len());
        for key in requested {
            match holders.get(&key).map(Vec::as_slice) {
                None | Some([]) => entries.push((key, None)),
                Some([one]) => entries.push((key, Some(*one))),
                Some(_) => complete = false,
            }
        }
        crate::deferred_counters::add(&SEEDED_KEYS, entries.len() as u64);
        if tracking {
            // 3.7 o-uniq: these answers assume the map still knows every
            // staged claimant; a reset since (a pass outside a unique
            // check's guard, during a batch prime) refuses them.
            if !self
                .unique_index
                .seed_tracked_keys(label, names, entries, staged)
            {
                return Ok(false);
            }
        } else if staged {
            self.unique_index.seed_staged_keys(label, names, entries);
        } else {
            self.unique_index.seed_committed_keys(label, names, entries);
        }
        Ok(complete)
    }

    /// The holders of `tuples` (aligned with sorted `names`) through a
    /// declared composite equality index over exactly those members, every
    /// candidate confirmed by `keep`. `None` when no such index answers.
    async fn composite_key_holders(
        &self,
        snapshot: &Snapshot<'_>,
        label: &str,
        names: &[String],
        tuples: &[&Vec<Value>],
        keep: &crate::read::IndexedNodeFilter<'_>,
    ) -> Result<Option<Vec<NodeId>>> {
        let Some(def) = self.schema().indexes.iter().find(|def| {
            def.label == label && {
                let mut members = def.properties.clone();
                members.sort();
                members == names
            }
        }) else {
            return Ok(None);
        };
        let declared = def.properties.clone();
        let mut ids: Vec<NodeId> = Vec::new();
        for tuple in tuples {
            for variant in tuple_variants(tuple).unwrap_or_default() {
                // Declaration order for the lookup.
                let values: Vec<Value> = declared
                    .iter()
                    .map(|member| {
                        let position = names.iter().position(|name| name == member);
                        position.map_or(Value::Null, |position| variant[position].clone())
                    })
                    .collect();
                let Some(found) = snapshot
                    .indexed_node_ids_by_property_tuple(label, &declared, &values)
                    .await?
                else {
                    return Ok(None);
                };
                ids.extend(found);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        if ids.len() > tuples.len().saturating_mul(4).saturating_add(16) {
            return Ok(None);
        }
        let views = snapshot.batch_lookup_nodes(label, &ids).await?;
        Ok(Some(
            ids.into_iter()
                .zip(views)
                .filter_map(|(id, view)| view.filter(|view| keep(view)).map(|_| id))
                .collect(),
        ))
    }

    /// The point seed of [`Self::unique_probe`] for a key that is not a
    /// single String: same guards as the String seed (knob, staged-overlay
    /// size, seeds per batch).
    pub(super) async fn try_point_seed_unique_any(
        &self,
        label: &str,
        names: &[String],
        values: &[&Value],
    ) -> Result<bool> {
        if !unique_point_seed_any_type_enabled() || !unique_point_seed_enabled() || label.is_empty()
        {
            return Ok(false);
        }
        // 3.7 o-uniq: a tracking map makes the staged overlay a point read
        // per candidate, so the staged-size cap only guards the walk.
        if self.pending_has_node_mutations()
            && self.staged_memtable.len() > MAX_STAGED_KEYS_FOR_POINT_SEED
            && !self.ensure_unique_staged_tracking(label, names)?
        {
            return Ok(false);
        }
        if self.point_seeds_taken() >= MAX_POINT_SEEDS_PER_BATCH {
            // Past the cap a label scan populates the complete map, which is
            // cheaper for a small label; a large one keeps seeding instead.
            if !self.unique_label_too_large_to_scan(label) {
                return Ok(false);
            }
            LARGE_LABEL_SEEDS.fetch_add(1, Ordering::Relaxed);
        }
        self.note_point_seed();
        let tuple: Vec<Value> = values.iter().map(|value| (*value).clone()).collect();
        Box::pin(self.seed_unique_keys_any(label, names, std::slice::from_ref(&tuple))).await
    }

    /// Seed a batch of unique keys of any indexable type before a statement
    /// checks them one row at a time (`UNWIND ... MERGE` / `CREATE` over an
    /// integer or composite unique key). `names` must be sorted, as the
    /// unique index keys them, and each tuple aligned with them. Returns how
    /// many tuples were offered (0 when the knob is off). A key the
    /// sidecars cannot answer stays unseeded: the per-row check falls back
    /// as before.
    pub async fn prime_unique_keys(
        &self,
        label: &str,
        names: &[String],
        tuples: &[Vec<Value>],
    ) -> Result<usize> {
        if !unique_point_seed_any_type_enabled()
            || !unique_point_seed_enabled()
            || label.is_empty()
            || tuples.is_empty()
            || !names.windows(2).all(|pair| pair[0] <= pair[1])
        {
            return Ok(0);
        }
        if self.pending_has_node_mutations()
            && self.staged_memtable.len()
                > tuples
                    .len()
                    .saturating_mul(MAX_STAGED_PER_TUPLE)
                    .max(MIN_STAGED_FOR_PRIME)
            && !self.ensure_unique_staged_tracking(label, names)?
        {
            return Ok(0);
        }
        Box::pin(self.seed_unique_keys_any(label, names, tuples)).await?;
        Ok(tuples.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_variants_pair_exact_integers_and_floats_only() {
        assert_eq!(
            strict_variants(&Value::I64(7)),
            vec![Value::I64(7), Value::F64(7.0)]
        );
        assert_eq!(
            strict_variants(&Value::F64(-3.0)),
            vec![Value::F64(-3.0), Value::I64(-3)]
        );
        assert_eq!(strict_variants(&Value::F64(2.5)), vec![Value::F64(2.5)]);
        assert_eq!(
            strict_variants(&Value::I64(i64::MAX)),
            vec![Value::I64(i64::MAX)]
        );
        assert_eq!(
            strict_variants(&Value::Str("a".into())),
            vec![Value::Str("a".into())]
        );
        let tuple = [Value::I64(1), Value::I64(2), Value::Str("x".into())];
        assert_eq!(tuple_variants(&tuple).unwrap().len(), 4);
        let wide: Vec<Value> = (0..5).map(Value::I64).collect();
        assert!(
            tuple_variants(&wide).is_none(),
            "32 variants is past the cap"
        );
    }
}

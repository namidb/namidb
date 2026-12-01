//! 3.6 c-write (stress-5): keep the level-0 NDV sketches out of every
//! commit's manifest body.
//!
//! Every node SST descriptor carries, per `(label, property)`, an HLL sketch
//! of its values (about 1 KiB of registers, about 2 KiB once JSON encodes
//! them). The manifest body is written on every commit, so with tens of
//! level-0 SSTs between compactions most of each commit's PUT was the same
//! sketches again (950 KB bodies, 900 KB of them sketches).
//!
//! HLL union is idempotent, so the level-0 sketches can be carried by ONE
//! descriptor per `(label, property)`: when a flush adds a level-0 node SST,
//! the sketches of the older level-0 descriptors for the keys it carries are
//! merged into its own, and theirs are replaced by a 20-byte marker naming
//! the descriptor that now holds them ([`marker`]). Markers that named a
//! folded descriptor are retargeted, so a marker always names the current
//! holder. The planner ([`marker_target`]) skips a marker whose holder is
//! live and still carries a real sketch for that key, and otherwise treats
//! the key's NDV as unknown, exactly like a descriptor without a sketch.
//!
//! Compatibility: the manifest format is unchanged. A 3.5.5 reader decodes a
//! marker as an HLL, fails its magic check and, as for any undecodable
//! sketch, reports that `(label, property)` without an NDV (its planner
//! falls back to the default selectivity); nothing else reads the sketches.
//! 3.6 cf-writes (WP-4): note the scope after a rollback to 3.5.5: one
//! marker makes the WHOLE `(label, property)` NDV unknown there (3.5.5
//! merges every descriptor's sketch and gives up at the first one it cannot
//! decode), across every SST, level 1 and up included, until compactions
//! have rewritten the level-0 descriptors that hold markers. Estimates only:
//! results are unaffected, plans may change. Run with
//! `NAMIDB_MANIFEST_NDV_FOLD=0` and let level 0 compact before a planned
//! rollback to avoid it. A store that never ran this build carries no marker.
//!
//! `NAMIDB_MANIFEST_NDV_FOLD=0` keeps one sketch per descriptor (3.5.5).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use uuid::Uuid;

use crate::manifest::{Manifest, SstKind, SstLevel};
use crate::sst::hll::Hll;
use crate::sst::stats::HllSketchBytes;

/// Marker magic: ASCII `"NDV>"` (an HLL starts with `"HLL+"`).
const MARKER_MAGIC: [u8; 4] = *b"NDV>";
const MARKER_LEN: usize = 4 + 16;

/// Whether flushes fold the level-0 sketches (default on).
pub fn fold_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_MANIFEST_NDV_FOLD"))
}

static FOLDED: AtomicU64 = AtomicU64::new(0);

/// Sketches folded into a newer level-0 descriptor since start.
pub fn folded_sketches() -> u64 {
    FOLDED.load(Ordering::Relaxed)
}

/// The marker that says "this key's values are in `holder`'s sketch".
pub fn marker(holder: &Uuid) -> HllSketchBytes {
    let mut bytes = Vec::with_capacity(MARKER_LEN);
    bytes.extend_from_slice(&MARKER_MAGIC);
    bytes.extend_from_slice(holder.as_bytes());
    HllSketchBytes(bytes)
}

/// The holder a marker names, or `None` when `bytes` is not a marker.
pub fn marker_target(bytes: &HllSketchBytes) -> Option<[u8; 16]> {
    let bytes = bytes.as_bytes();
    if bytes.len() != MARKER_LEN || bytes[..4] != MARKER_MAGIC {
        return None;
    }
    let mut id = [0u8; 16];
    id.copy_from_slice(&bytes[4..]);
    Some(id)
}

/// 3.6 c-int2: whether a compaction install accepts a Nodes input whose
/// descriptor changed only because a flush folded its sketches into a newer
/// level-0 holder (`NAMIDB_COMPACT_INPUT_NDV_FOLD_TOLERANT`, default on;
/// `0` requires the exact descriptor again, so any flush that lands during
/// a compaction's prepare abandons that compaction as stale).
fn fold_tolerant_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_COMPACT_INPUT_NDV_FOLD_TOLERANT"))
}

static FOLD_TOLERATED: AtomicU64 = AtomicU64::new(0);

/// Compaction inputs accepted although a flush had folded their sketches
/// since the prepare (3.6 c-int2).
pub fn fold_tolerated_inputs() -> u64 {
    FOLD_TOLERATED.load(Ordering::Relaxed)
}

/// Whether `current` (in the manifest a compaction installs into) is the
/// prepare's `input`, allowing only the change [`fold_l0_sketches`] makes:
/// a sketch replaced by a marker (HLL union is idempotent, and the holder
/// the marker names keeps those values). Every other field must be equal.
pub(crate) fn same_input_modulo_fold(
    current: &crate::manifest::SstDescriptor,
    input: &crate::manifest::SstDescriptor,
) -> bool {
    if current == input {
        return true;
    }
    if !fold_tolerant_enabled()
        || !is_l0_nodes(current.kind, current.level)
        || current.per_label_property_stats.len() != input.per_label_property_stats.len()
    {
        return false;
    }
    let mut adopted = current.clone();
    let mut folded = false;
    for (mine, theirs) in adopted
        .per_label_property_stats
        .iter_mut()
        .zip(&input.per_label_property_stats)
    {
        if mine.ndv_estimate != theirs.ndv_estimate
            && mine.ndv_estimate.as_ref().and_then(marker_target).is_some()
        {
            mine.ndv_estimate = theirs.ndv_estimate.clone();
            folded = true;
        }
    }
    let same = folded && &adopted == input;
    if same {
        FOLD_TOLERATED.fetch_add(1, Ordering::Relaxed);
    }
    same
}

fn is_l0_nodes(kind: SstKind, level: SstLevel) -> bool {
    kind == SstKind::Nodes && level == SstLevel::L0
}

/// Fold the level-0 sketches of `next` into the level-0 node descriptors a
/// flush just added (`new_ids`, already in `next.ssts`), in order.
pub(crate) fn fold_l0_sketches(next: &mut Manifest, new_ids: &[Uuid]) {
    for new_id in new_ids {
        let Some(holder) = next
            .ssts
            .iter()
            .position(|d| d.id == *new_id && is_l0_nodes(d.kind, d.level))
        else {
            continue;
        };
        let mut own = std::mem::take(&mut next.ssts[holder].per_label_property_stats);
        for stat in &mut own {
            let Some(mut merged) = stat
                .ndv_estimate
                .as_ref()
                .and_then(|bytes| Hll::from_bytes(bytes.as_bytes()).ok())
            else {
                continue;
            };
            let mut folded: Vec<[u8; 16]> = Vec::new();
            for (index, other) in next.ssts.iter_mut().enumerate() {
                if index == holder || !is_l0_nodes(other.kind, other.level) {
                    continue;
                }
                for theirs in &mut other.per_label_property_stats {
                    if theirs.label_id != stat.label_id || theirs.property != stat.property {
                        continue;
                    }
                    let Some(sketch) = theirs
                        .ndv_estimate
                        .as_ref()
                        .and_then(|bytes| Hll::from_bytes(bytes.as_bytes()).ok())
                    else {
                        continue;
                    };
                    if merged.merge(&sketch).is_ok() {
                        theirs.ndv_estimate = Some(marker(new_id));
                        folded.push(*other.id.as_bytes());
                    }
                }
            }
            if folded.is_empty() {
                continue;
            }
            // Markers that named a folded descriptor name the new holder.
            for (index, other) in next.ssts.iter_mut().enumerate() {
                if index == holder || !is_l0_nodes(other.kind, other.level) {
                    continue;
                }
                for theirs in &mut other.per_label_property_stats {
                    if theirs.label_id != stat.label_id || theirs.property != stat.property {
                        continue;
                    }
                    if theirs
                        .ndv_estimate
                        .as_ref()
                        .and_then(marker_target)
                        .is_some_and(|target| folded.contains(&target))
                    {
                        theirs.ndv_estimate = Some(marker(new_id));
                    }
                }
            }
            FOLDED.fetch_add(folded.len() as u64, Ordering::Relaxed);
            stat.ndv_estimate = Some(HllSketchBytes(merged.to_bytes()));
        }
        next.ssts[holder].per_label_property_stats = own;
    }
}

/// Before `removed` leave `next`: for each `(label, property)` sketch a
/// removed level-0 holder carries for markers on a SURVIVING descriptor,
/// move the sketch (the union) to the newest such survivor and retarget the
/// other survivors' markers to it. Without this a compaction that takes the
/// holder but not every descriptor it holds for (a capped level-0 run)
/// would leave those keys without an NDV. Runs whether or not folding is
/// enabled, so a store folded earlier stays whole after the knob is off.
pub(crate) fn rehome_before_remove(next: &mut Manifest, removed: &std::collections::HashSet<Uuid>) {
    if removed.is_empty() {
        return;
    }
    let holders: Vec<usize> = next
        .ssts
        .iter()
        .enumerate()
        .filter(|(_, d)| removed.contains(&d.id) && is_l0_nodes(d.kind, d.level))
        .map(|(index, _)| index)
        .collect();
    for holder in holders {
        let holder_id = *next.ssts[holder].id.as_bytes();
        for stat_index in 0..next.ssts[holder].per_label_property_stats.len() {
            let stat = &next.ssts[holder].per_label_property_stats[stat_index];
            let Some(sketch) = stat.ndv_estimate.clone() else {
                continue;
            };
            if marker_target(&sketch).is_some() {
                continue;
            }
            let (label_id, property) = (stat.label_id, stat.property.clone());
            // Survivors whose marker names this holder for this key,
            // newest (highest max_lsn) first.
            let mut survivors: Vec<(usize, usize, u64)> = Vec::new();
            for (index, other) in next.ssts.iter().enumerate() {
                if removed.contains(&other.id) || !is_l0_nodes(other.kind, other.level) {
                    continue;
                }
                for (si, theirs) in other.per_label_property_stats.iter().enumerate() {
                    if theirs.label_id == label_id
                        && theirs.property == property
                        && theirs.ndv_estimate.as_ref().and_then(marker_target) == Some(holder_id)
                    {
                        survivors.push((index, si, other.max_lsn));
                    }
                }
            }
            let Some(&(heir, heir_stat, _)) = survivors.iter().max_by_key(|(_, _, lsn)| *lsn)
            else {
                continue;
            };
            let heir_id = next.ssts[heir].id;
            for (index, si, _) in survivors {
                next.ssts[index].per_label_property_stats[si].ndv_estimate = Some(marker(&heir_id));
            }
            next.ssts[heir].per_label_property_stats[heir_stat].ndv_estimate = Some(sketch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::PerLabelPropertyStat;
    use crate::sst::stats::StatScalar;

    fn descriptor(level: u32, values: std::ops::Range<i64>) -> crate::manifest::SstDescriptor {
        let mut hll = Hll::with_default_precision();
        for value in values.clone() {
            hll.add_scalar(&StatScalar::Int64(value));
        }
        let id = Uuid::new_v4();
        let mut d: crate::manifest::SstDescriptor = serde_json::from_value(serde_json::json!({
            "id": id, "kind": "Nodes", "scope": "", "level": level,
            "path": format!("sst/level{level}/{id}-nodes.parquet"), "size_bytes": 1,
            "row_count": values.end - values.start, "created_at": "2026-11-29T00:00:00Z",
            "min_key": "AQAAAAAAAAAAAAAAAAAAAA==", "max_key": "AQAAAAAAAAAAAAAAAAAAAA==",
            "min_lsn": 1, "max_lsn": 1, "schema_version_min": 0, "schema_version_max": 0,
            "kind_specific": {"kind": "Nodes", "tombstone_count": 0}
        }))
        .unwrap();
        d.per_label_property_stats = vec![PerLabelPropertyStat {
            label_id: 0,
            property: "k".into(),
            null_count: 0,
            min: None,
            max: None,
            ndv_estimate: Some(HllSketchBytes(hll.to_bytes())),
        }];
        d
    }

    fn sketch(d: &crate::manifest::SstDescriptor) -> &HllSketchBytes {
        d.per_label_property_stats[0].ndv_estimate.as_ref().unwrap()
    }

    #[test]
    fn one_l0_descriptor_carries_the_union_and_the_body_shrinks() {
        let mut next = Manifest::empty(crate::fence::Epoch(1), Uuid::new_v4());
        let compacted = descriptor(1, 0..500);
        next.ssts.push(compacted.clone());
        let mut union = Hll::with_default_precision();
        for i in 0..8 {
            let d = descriptor(0, (i * 100)..(i * 100 + 100));
            union
                .merge(&Hll::from_bytes(sketch(&d).as_bytes()).unwrap())
                .unwrap();
            next.ssts.push(d);
        }
        let before = serde_json::to_vec(&next).unwrap().len();
        // A flush adds a new level-0 SST; then another.
        for round in 0..2 {
            let d = descriptor(0, (1000 + round * 50)..(1050 + round * 50));
            union
                .merge(&Hll::from_bytes(sketch(&d).as_bytes()).unwrap())
                .unwrap();
            let id = d.id;
            next.ssts.push(d);
            fold_l0_sketches(&mut next, &[id]);
            let holder = next.ssts.iter().find(|d| d.id == id).unwrap();
            assert_eq!(
                Hll::from_bytes(sketch(holder).as_bytes())
                    .unwrap()
                    .estimate(),
                union.estimate(),
                "the holder carries the union of every level-0 sketch"
            );
            for other in next
                .ssts
                .iter()
                .filter(|d| d.level == SstLevel::L0 && d.id != id)
            {
                assert_eq!(marker_target(sketch(other)), Some(*id.as_bytes()));
            }
        }
        // The compacted SST keeps its own sketch.
        assert_eq!(sketch(&next.ssts[0]), sketch(&compacted));
        let after = serde_json::to_vec(&next).unwrap().len();
        let real = next
            .ssts
            .iter()
            .filter(|d| Hll::from_bytes(sketch(d).as_bytes()).is_ok())
            .count();
        assert_eq!(real, 2, "the compacted SST and one level-0 holder");
        assert!(
            after < before,
            "two more descriptors, yet a smaller body: {before} -> {after}"
        );
        // A compaction that takes the holder but leaves two level-0
        // descriptors hands the union to the newest of them.
        let holder_id = next.ssts.last().unwrap().id;
        let survivors: Vec<Uuid> = next.ssts[1..3].iter().map(|d| d.id).collect();
        let mut removed: std::collections::HashSet<Uuid> = next.ssts.iter().map(|d| d.id).collect();
        for id in &survivors {
            removed.remove(id);
        }
        removed.remove(&next.ssts[0].id);
        assert!(removed.contains(&holder_id));
        let mut compacted_next = next.clone();
        rehome_before_remove(&mut compacted_next, &removed);
        compacted_next.ssts.retain(|d| !removed.contains(&d.id));
        let heirs: Vec<&crate::manifest::SstDescriptor> = compacted_next
            .ssts
            .iter()
            .filter(|d| d.level == SstLevel::L0)
            .collect();
        assert_eq!(heirs.len(), 2);
        let real: Vec<_> = heirs
            .iter()
            .filter(|d| marker_target(sketch(d)).is_none())
            .collect();
        assert_eq!(real.len(), 1, "one survivor carries the union");
        assert_eq!(
            Hll::from_bytes(sketch(real[0]).as_bytes())
                .unwrap()
                .estimate(),
            union.estimate()
        );
        for d in &heirs {
            if let Some(target) = marker_target(sketch(d)) {
                assert_eq!(target, *real[0].id.as_bytes());
            }
        }
        // A 3.5.5 reader decodes a marker as a broken sketch, never panics.
        let marker = marker(&Uuid::new_v4());
        assert!(Hll::from_bytes(marker.as_bytes()).is_err());
    }
}

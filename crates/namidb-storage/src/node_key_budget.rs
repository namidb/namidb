//! The distinct node property keys of a namespace, counted at the staging
//! chokepoint so that a write the property pages cannot hold is refused
//! before it is staged.
//!
//! One node SST spans every label, and its property page catalog holds at
//! most `NAMIDB_NODE_PROPERTY_MAX_PROPERTIES` names (65,536) in at most
//! `NAMIDB_NODE_PROPERTY_MAX_CATALOG_BYTES` (16 MiB), each name 1 to
//! `NAMIDB_NODE_PROPERTY_MAX_NAME_BYTES` (1,024) bytes long. A compaction
//! writes the union of its inputs' names, so a namespace whose node property
//! names (flushed SSTs, memtable and staged rows together) stay within those
//! ceilings can always be flushed and compacted. 3.7.0 checked them only
//! when it built the pages: a write past them was acknowledged and then every
//! flush and compaction of the namespace failed.
//!
//! The count is a set of names: exact while no property is removed. A name
//! whose last value was removed stays counted until no stored row holds it:
//! once the count is at least half a ceiling, every flush and compaction
//! counts the names again from what the node SSTs and the memtable hold
//! ([`NodeKeyBudget::replace_known`]), so a name is freed by the flush that
//! writes its removal (when its values were never flushed) or by the
//! compaction that merges its flushed values away. The refusal errs on the
//! side of the storage, never past it. The check costs one hash lookup per
//! property of a written node; nothing is read from the store. A record
//! whose names are exactly the last recorded record's (most rows of a bulk
//! write) costs one comparison of the names instead
//! ([`NodeKeyBudget::last_names`]).

use std::collections::{BTreeMap, HashSet};

use namidb_core::value::Value;

use crate::error::{Error, Result};
use crate::sst::nodes::property_pages::NodePropertyPageConfig;

/// Bytes one name takes in the property page catalog besides its own.
pub(crate) const CATALOG_ENTRY_FIXED_BYTES: u64 = 92;

/// The ceilings of [`NodePropertyPageConfig`] a write must stay within.
#[derive(Debug, Clone, Copy)]
struct Limits {
    max_properties: usize,
    max_catalog_bytes: u64,
    max_name_bytes: usize,
}

/// Distinct node property names of one namespace: durable ones (flushed,
/// in the memtable, or committed in this session) and the ones staged rows
/// add, each with the staged record that first wrote it.
#[derive(Debug, Default)]
pub(crate) struct NodeKeyBudget {
    /// `None`: not checked (a concurrent-write fork; the writer checks when
    /// it stages the fork's rows), or limits not loaded yet.
    limits: Option<Limits>,
    known: HashSet<String>,
    known_bytes: u64,
    /// (staged record index, name) for names no durable row holds.
    staged: Vec<(usize, String)>,
    staged_set: HashSet<String>,
    staged_bytes: u64,
    /// The names of the last record [`Self::observe`] recorded, in order:
    /// every one of them is counted (durable or staged) until a name leaves
    /// the count ([`Self::rollback_to`], [`Self::replace_known`], which
    /// clear it). A record with exactly these names adds nothing and needs
    /// no hash lookup: 3.8.0 checked and recorded every property of every
    /// row with four lookups, which made a bulk CREATE measurably slower
    /// than 3.7.0.
    last_names: Vec<String>,
    /// Slow-path passes (tests).
    #[cfg(test)]
    lookups: std::sync::atomic::AtomicUsize,
}

fn catalog_bytes(name: &str) -> u64 {
    CATALOG_ENTRY_FIXED_BYTES + name.len() as u64
}

impl NodeKeyBudget {
    /// A budget with the configured ceilings and no names yet.
    pub(crate) fn from_env() -> Result<Self> {
        let config = NodePropertyPageConfig::from_env()?;
        Ok(Self {
            limits: Some(Limits {
                max_properties: config.max_properties as usize,
                max_catalog_bytes: config.max_catalog_bytes as u64,
                max_name_bytes: config.max_property_name_bytes,
            }),
            ..Self::default()
        })
    }

    /// Names durable rows already hold (seeded at open).
    pub(crate) fn extend_known<I, S>(&mut self, names: I)
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for name in names {
            let name = name.as_ref();
            if !self.known.contains(name) {
                self.known_bytes += catalog_bytes(name);
                self.known.insert(name.to_string());
            }
        }
    }

    /// Distinct names counted now (durable and staged).
    pub(crate) fn len(&self) -> usize {
        self.known.len() + self.staged_set.len()
    }

    /// The property name ceiling, when checked.
    pub(crate) fn max_properties(&self) -> Option<usize> {
        self.limits.map(|limits| limits.max_properties)
    }

    /// Whether the count is at least half of a ceiling, where a recount
    /// after a flush or a compaction is worth its cost (it reads the node
    /// SSTs' name sets and decodes the memtable's node rows).
    pub(crate) fn near_limit(&self) -> bool {
        let Some(limits) = self.limits else {
            return false;
        };
        self.len().saturating_mul(2) >= limits.max_properties
            || (self.known_bytes + self.staged_bytes).saturating_mul(2) >= limits.max_catalog_bytes
    }

    /// Replace the durable names with `names`, a fresh count of what the
    /// stored rows hold (the node SSTs and the memtable). A staged name that
    /// a stored row holds too becomes durable; the others stay staged.
    pub(crate) fn replace_known(&mut self, names: HashSet<String>) {
        if self.limits.is_none() {
            return;
        }
        self.last_names.clear();
        self.known_bytes = names.iter().map(|name| catalog_bytes(name)).sum();
        self.known = names;
        let known = &self.known;
        let mut freed = 0u64;
        self.staged.retain(|(_, name)| {
            let durable = known.contains(name.as_str());
            if durable {
                freed += catalog_bytes(name);
            }
            !durable
        });
        self.staged_set
            .retain(|name| !known.contains(name.as_str()));
        self.staged_bytes -= freed;
    }

    /// Refuse `properties` when storing them would take the namespace's
    /// node property names past what the property pages hold, or when a
    /// name is empty or longer than they keep. Stages nothing.
    pub(crate) fn check(&self, properties: &BTreeMap<String, Value>) -> Result<()> {
        let Some(limits) = self.limits else {
            return Ok(());
        };
        if self.counted_as_last(properties) {
            return Ok(());
        }
        #[cfg(test)]
        self.lookups
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut new = 0usize;
        let mut new_bytes = 0u64;
        for name in properties.keys() {
            if self.known.contains(name.as_str()) || self.staged_set.contains(name.as_str()) {
                continue;
            }
            if name.is_empty() || name.len() > limits.max_name_bytes {
                return Err(Error::PropertyKeyLimit {
                    detail: format!(
                        "a node property name of {} bytes cannot be stored (names of 1 to {} \
                         bytes can)",
                        name.len(),
                        limits.max_name_bytes
                    ),
                    limit: limits.max_name_bytes as u64,
                    setting: "NAMIDB_NODE_PROPERTY_MAX_NAME_BYTES",
                });
            }
            new += 1;
            new_bytes += catalog_bytes(name);
        }
        if new == 0 {
            return Ok(());
        }
        let count = self.len() + new;
        if count > limits.max_properties {
            return Err(Error::PropertyKeyLimit {
                detail: format!(
                    "this write would give the namespace's nodes {count} distinct property \
                     names; at most {} can be stored (a name is freed when no node holds it \
                     any more: at the next flush, or at the next compaction when its values \
                     were already flushed)",
                    limits.max_properties
                ),
                limit: limits.max_properties as u64,
                setting: "NAMIDB_NODE_PROPERTY_MAX_PROPERTIES",
            });
        }
        let bytes = self.known_bytes + self.staged_bytes + new_bytes;
        if bytes > limits.max_catalog_bytes {
            return Err(Error::PropertyKeyLimit {
                detail: format!(
                    "this write would make the namespace's node property names take {bytes} \
                     bytes of catalog; at most {} can be stored (a name is freed when no node \
                     holds it any more: at the next flush, or at the next compaction when its \
                     values were already flushed)",
                    limits.max_catalog_bytes
                ),
                limit: limits.max_catalog_bytes,
                setting: "NAMIDB_NODE_PROPERTY_MAX_CATALOG_BYTES",
            });
        }
        Ok(())
    }

    /// Record the names staged record `record_index` adds (after
    /// [`Self::check`] passed and the record was staged).
    pub(crate) fn observe(&mut self, record_index: usize, properties: &BTreeMap<String, Value>) {
        if self.limits.is_none() || self.counted_as_last(properties) {
            return;
        }
        #[cfg(test)]
        self.lookups
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        for name in properties.keys() {
            if self.known.contains(name.as_str()) || self.staged_set.contains(name.as_str()) {
                continue;
            }
            self.staged_bytes += catalog_bytes(name);
            self.staged_set.insert(name.clone());
            self.staged.push((record_index, name.clone()));
        }
        // Every name of `properties` is counted now.
        self.last_names.clear();
        self.last_names.extend(properties.keys().cloned());
    }

    /// Whether `properties` has exactly the names of the last recorded
    /// record, all of which are still counted.
    #[inline]
    fn counted_as_last(&self, properties: &BTreeMap<String, Value>) -> bool {
        !self.last_names.is_empty()
            && properties.len() == self.last_names.len()
            && properties
                .keys()
                .zip(&self.last_names)
                .all(|(name, last)| name == last)
    }

    /// Forget the names staged records at or after `records` added.
    pub(crate) fn rollback_to(&mut self, records: usize) {
        while let Some((index, _)) = self.staged.last() {
            if *index < records {
                break;
            }
            self.last_names.clear();
            let (_, name) = self.staged.pop().expect("checked above");
            self.staged_bytes -= catalog_bytes(&name);
            self.staged_set.remove(&name);
        }
    }

    /// The first `records` staged records are durable; later ones stay
    /// staged, re-indexed (as [`crate::ingest`]'s pending types do).
    pub(crate) fn commit_prefix(&mut self, records: usize) {
        let mut keep = Vec::new();
        for (index, name) in self.staged.drain(..) {
            if index < records {
                self.staged_set.remove(&name);
                self.staged_bytes -= catalog_bytes(&name);
                self.known_bytes += catalog_bytes(&name);
                self.known.insert(name);
            } else {
                keep.push((index - records, name));
            }
        }
        self.staged = keep;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget(max_properties: usize) -> NodeKeyBudget {
        NodeKeyBudget {
            limits: Some(Limits {
                max_properties,
                max_catalog_bytes: 16 * 1024 * 1024,
                max_name_bytes: 1024,
            }),
            ..NodeKeyBudget::default()
        }
    }

    fn props(names: &[&str]) -> BTreeMap<String, Value> {
        names
            .iter()
            .map(|name| (name.to_string(), Value::I64(1)))
            .collect()
    }

    #[test]
    fn exact_at_the_limit_and_rolled_back_names_free_their_place() {
        let mut b = budget(3);
        b.extend_known(["a"]);
        let two = props(&["a", "b", "c"]);
        b.check(&two).unwrap();
        b.observe(0, &two);
        assert_eq!(b.len(), 3);
        // Known names never count twice.
        b.check(&props(&["a", "b", "c"])).unwrap();
        let err = b.check(&props(&["d"])).unwrap_err();
        assert!(
            matches!(err, Error::PropertyKeyLimit { limit: 3, .. }),
            "{err}"
        );
        b.rollback_to(0);
        assert_eq!(b.len(), 1);
        b.check(&props(&["b", "d"])).unwrap();
        b.observe(0, &props(&["b", "d"]));
        b.observe(1, &props(&["e"]));
        b.commit_prefix(1);
        assert_eq!(b.len(), 4 - 1 + 1);
        assert!(b.known.contains("d") && b.staged == vec![(0, "e".to_string())]);
    }

    #[test]
    fn a_recount_frees_names_no_stored_row_holds() {
        let mut b = budget(4);
        b.extend_known(["a", "b", "c"]);
        b.check(&props(&["d"])).unwrap();
        b.observe(0, &props(&["d"]));
        assert!(b.check(&props(&["e"])).is_err());
        assert!(b.near_limit());
        // The stored rows now hold `a` and `d` only (`d` was committed).
        b.replace_known(["a".to_string(), "d".to_string()].into_iter().collect());
        assert_eq!(b.len(), 2);
        assert!(b.staged.is_empty() && b.staged_set.is_empty() && b.staged_bytes == 0);
        assert_eq!(b.known_bytes, 2 * CATALOG_ENTRY_FIXED_BYTES + 2);
        b.check(&props(&["e", "f"])).unwrap();
        // A staged name no stored row holds stays staged.
        b.observe(0, &props(&["e"]));
        b.replace_known(["a".to_string()].into_iter().collect());
        assert_eq!(b.len(), 2);
        b.rollback_to(0);
        assert_eq!(b.len(), 1);
        assert!(!budget(10).near_limit());
    }

    #[test]
    fn names_the_catalog_cannot_hold_are_refused() {
        let b = budget(10);
        assert!(b.check(&props(&[""])).is_err());
        let long = "x".repeat(1025);
        assert!(b.check(&props(&[long.as_str()])).is_err());
        let mut small = NodeKeyBudget {
            limits: Some(Limits {
                max_properties: 100,
                max_catalog_bytes: 2 * (CATALOG_ENTRY_FIXED_BYTES + 1),
                max_name_bytes: 1024,
            }),
            ..NodeKeyBudget::default()
        };
        small.check(&props(&["a", "b"])).unwrap();
        small.observe(0, &props(&["a", "b"]));
        assert!(small.check(&props(&["c"])).is_err());
    }

    /// Rows with the names of the last recorded row skip the lookups; a
    /// rollback or a recount that drops one of those names makes the next
    /// row count them again.
    #[test]
    fn rows_with_the_last_rows_names_skip_the_lookups_until_a_name_leaves() {
        let mut b = budget(3);
        let row = props(&["s", "v"]);
        b.check(&row).unwrap();
        b.observe(0, &row);
        assert_eq!(b.lookups.load(std::sync::atomic::Ordering::Relaxed), 2);
        for i in 1..1000 {
            b.check(&row).unwrap();
            b.observe(i, &row);
        }
        assert_eq!(
            b.lookups.load(std::sync::atomic::Ordering::Relaxed),
            2,
            "same names: no lookup"
        );
        assert_eq!(b.len(), 2);
        // A rollback past the record that staged the names frees them: the
        // next row counts them again, and the limit sees them.
        b.rollback_to(0);
        assert_eq!(b.len(), 0);
        b.check(&row).unwrap();
        b.observe(0, &row);
        assert_eq!(b.len(), 2);
        assert!(b.lookups.load(std::sync::atomic::Ordering::Relaxed) > 2);
        b.check(&props(&["s", "v", "w"])).unwrap();
        assert!(b.check(&props(&["s", "v", "w", "x"])).is_err());
        // A recount that keeps none of them frees them too.
        b.commit_prefix(1);
        b.replace_known(HashSet::new());
        assert_eq!(b.len(), 0);
        let before = b.lookups.load(std::sync::atomic::Ordering::Relaxed);
        b.check(&row).unwrap();
        b.observe(0, &row);
        assert_eq!(b.len(), 2, "counted again after the recount");
        assert!(b.lookups.load(std::sync::atomic::Ordering::Relaxed) > before);
        // Other names, or a subset, take the full path.
        let before = b.lookups.load(std::sync::atomic::Ordering::Relaxed);
        b.check(&props(&["s"])).unwrap();
        assert_eq!(
            b.lookups.load(std::sync::atomic::Ordering::Relaxed),
            before + 1
        );
    }

    #[test]
    fn an_unchecked_budget_takes_anything() {
        let mut b = NodeKeyBudget::default();
        let names: Vec<String> = (0..10).map(|i| format!("p{i}")).collect();
        let many: BTreeMap<String, Value> =
            names.iter().map(|n| (n.clone(), Value::Null)).collect();
        b.check(&many).unwrap();
        b.observe(0, &many);
        assert_eq!(b.len(), 0);
    }
}

//! 3.7: a hasher for the node-id maps and sets an expansion builds for every
//! batch of endpoints (which endpoints a seed reaches, the window they were
//! resolved in, their views or row values).
//!
//! The standard library's SipHash spends most of such a lookup on hashing
//! sixteen bytes; this one folds the id's two 64-bit halves with a 128-bit
//! multiply, seeded once per process from the standard random state so the
//! bucket layout is not predictable from outside.
//! `NAMIDB_EXPAND_ID_HASH=0` uses SipHash again (same maps, same answers).

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;

use namidb_core::id::NodeId;

/// A map keyed by node id inside one operator.
pub(crate) type IdMap<V> = HashMap<NodeId, V, IdBuildHasher>;
/// A set of node ids inside one operator.
pub(crate) type IdSet = HashSet<NodeId, IdBuildHasher>;

const MUL: u64 = 0x9E37_79B9_7F4A_7C15;
const MUL2: u64 = 0xD6E8_FEB8_6659_FD93;

#[inline]
fn fold(a: u64, b: u64) -> u64 {
    let product = u128::from(a).wrapping_mul(u128::from(b));
    (product as u64) ^ ((product >> 64) as u64)
}

fn seeds() -> (u64, bool) {
    static SEEDS: OnceLock<(u64, bool)> = OnceLock::new();
    *SEEDS.get_or_init(|| {
        let seed = std::collections::hash_map::RandomState::new().hash_one(0x6e61_6d69u64);
        let fast = !namidb_storage::background::env_flag_off("NAMIDB_EXPAND_ID_HASH");
        (seed | 1, fast)
    })
}

/// See the module documentation.
#[derive(Clone)]
pub(crate) struct IdBuildHasher {
    seed: u64,
    /// `None`: the fast hash; `Some`: SipHash (switched off).
    sip: Option<std::collections::hash_map::RandomState>,
}

impl Default for IdBuildHasher {
    fn default() -> Self {
        let (seed, fast) = seeds();
        Self {
            seed,
            sip: (!fast).then(std::collections::hash_map::RandomState::new),
        }
    }
}

impl BuildHasher for IdBuildHasher {
    type Hasher = IdHasher;

    #[inline]
    fn build_hasher(&self) -> IdHasher {
        match &self.sip {
            None => IdHasher::Fast(self.seed),
            Some(state) => IdHasher::Sip(state.build_hasher()),
        }
    }
}

pub(crate) enum IdHasher {
    Fast(u64),
    Sip(std::collections::hash_map::DefaultHasher),
}

impl Hasher for IdHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        match self {
            IdHasher::Fast(state) => {
                let (words, rest) = bytes.as_chunks::<8>();
                for word in words {
                    *state = fold(*state ^ u64::from_le_bytes(*word), MUL);
                }
                if !rest.is_empty() {
                    let mut word = [0u8; 8];
                    word[..rest.len()].copy_from_slice(rest);
                    *state = fold(*state ^ u64::from_le_bytes(word) ^ (rest.len() as u64), MUL);
                }
            }
            IdHasher::Sip(hasher) => hasher.write(bytes),
        }
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        match self {
            IdHasher::Fast(state) => *state = fold(*state ^ value, MUL),
            IdHasher::Sip(hasher) => hasher.write_u64(value),
        }
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        match self {
            IdHasher::Fast(state) => fold(*state, MUL2),
            IdHasher::Sip(hasher) => hasher.finish(),
        }
    }
}

/// An empty [`IdMap`] with room for `capacity` ids.
pub(crate) fn id_map<V>(capacity: usize) -> IdMap<V> {
    HashMap::with_capacity_and_hasher(capacity, IdBuildHasher::default())
}

/// An empty [`IdSet`] with room for `capacity` ids.
pub(crate) fn id_set(capacity: usize) -> IdSet {
    HashSet::with_capacity_and_hasher(capacity, IdBuildHasher::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_spread_over_buckets_and_maps_behave_as_maps() {
        let ids: Vec<NodeId> = (0..20_000).map(|_| NodeId::new()).collect();
        let mut map = id_map(0);
        for (i, id) in ids.iter().enumerate() {
            assert!(map.insert(*id, i).is_none());
        }
        for (i, id) in ids.iter().enumerate() {
            assert_eq!(map.get(id), Some(&i));
        }
        assert!(!map.contains_key(&NodeId::new()));
        // The low bits (bucket index) and top seven bits (tag) both vary.
        let builder = IdBuildHasher::default();
        let mut low = HashSet::new();
        let mut top = HashSet::new();
        for id in &ids {
            let hash = builder.hash_one(id);
            low.insert(hash & 0xfff);
            top.insert(hash >> 57);
        }
        assert!(low.len() > 3_500, "low bits: {}", low.len());
        assert_eq!(top.len(), 128);
        // Sequential ids (time-ordered, same random tail) spread too.
        let base = ids[0].0.as_u128();
        let mut low = HashSet::new();
        for i in 0..4096u128 {
            let id = NodeId(uuid::Uuid::from_u128(base.wrapping_add(i << 64)));
            low.insert(builder.hash_one(id) & 0xfff);
        }
        assert!(low.len() > 2_000, "sequential low bits: {}", low.len());
        let mut set = id_set(4);
        set.extend(ids.iter().copied().take(100));
        assert_eq!(set.len(), 100);
    }
}

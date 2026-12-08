//! In-memory node directory of a node SST (3.7).
//!
//! The projected read ([`super::Snapshot::batch_lookup_nodes_projected`])
//! finds an id's physical row in an SST's structural index. That index keeps
//! the SST's ids sorted, and a binary search over millions of 16-byte ids
//! misses the processor cache at nearly every step: on a large SST it was
//! the single most expensive part of reading one property of many
//! endpoints.
//!
//! [`IdTable`] is an open-addressing hash table over the same ids: a slot
//! holds `row + 1` (0 = empty), and an id is found by hashing it and
//! comparing it with the structural index's id of the row in the slot, so
//! the table stores four bytes per slot and no copy of the ids. A lookup
//! costs one probe sequence (usually one cache line) and one id comparison.
//! The table is built from the structural index's ids in memory (nothing
//! new is written), kept inside that index and weighed with it in the
//! projected-read cache, so its budget, eviction and the memory guard's
//! reclaim cover it.
//!
//! `NAMIDB_NODE_DIRECTORY=0` builds no table and reads as 3.7's first
//! projected reads did (binary search, a hash map per chunk).

/// Hash of a 16-byte id. Ids may be time-ordered (UUID v7) or crafted with
/// constant halves, so both halves are mixed into the high bits the table
/// index is taken from.
#[inline]
fn hash(id: &[u8; 16]) -> u64 {
    let (hi, lo) = id.split_at(8);
    let hi = u64::from_le_bytes(hi.try_into().expect("8 bytes"));
    let lo = u64::from_le_bytes(lo.try_into().expect("8 bytes"));
    let h = (hi.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(26) ^ lo)
        .wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^ (h >> 29)
}

/// Id to physical row of one node SST (see the module documentation).
#[derive(Debug)]
pub(crate) struct IdTable {
    /// `row + 1` per slot, `0` for an empty slot; the length is a power of
    /// two at least one and a half times the row count.
    slots: Box<[u32]>,
    shift: u32,
}

impl IdTable {
    /// Bytes a table over `rows` rows takes at most.
    pub(crate) fn estimate(rows: u64) -> usize {
        usize::try_from(Self::capacity(rows).unwrap_or(0))
            .unwrap_or(usize::MAX)
            .saturating_mul(4)
    }

    fn capacity(rows: u64) -> Option<u64> {
        rows.checked_add(rows / 2)?
            .max(16)
            .checked_next_power_of_two()
    }

    /// The table over `ids` (row `i` holds `ids[i]`, every id distinct);
    /// `None` when the rows do not fit a `u32` slot.
    pub(crate) fn build(ids: &[[u8; 16]]) -> Option<Self> {
        let rows = u32::try_from(ids.len())
            .ok()
            .filter(|rows| *rows < u32::MAX)?;
        let capacity = usize::try_from(Self::capacity(u64::from(rows))?).ok()?;
        let shift = 64 - capacity.trailing_zeros();
        let mask = capacity - 1;
        let mut slots = vec![0u32; capacity].into_boxed_slice();
        for (row, id) in ids.iter().enumerate() {
            let mut at = (hash(id) >> shift) as usize;
            while slots[at] != 0 {
                at = (at + 1) & mask;
            }
            slots[at] = row as u32 + 1;
        }
        Some(Self { slots, shift })
    }

    /// The row of `id`, comparing against `ids` (the ids the table was
    /// built from).
    #[inline]
    pub(crate) fn find(&self, ids: &[[u8; 16]], id: &[u8; 16]) -> Option<usize> {
        let mask = self.slots.len() - 1;
        let mut at = (hash(id) >> self.shift) as usize;
        loop {
            let slot = self.slots[at];
            if slot == 0 {
                return None;
            }
            let row = (slot - 1) as usize;
            if ids.get(row) == Some(id) {
                return Some(row);
            }
            at = (at + 1) & mask;
        }
    }

    /// [`Self::find`] for many ids, appended to `out` in order. Two passes,
    /// each over independent loads, so the processor overlaps their cache
    /// misses: every id's first slot, then the id of each slot's row; only
    /// an id whose first slot holds another one probes further.
    pub(crate) fn find_batch(
        &self,
        ids: &[[u8; 16]],
        keys: &[&[u8; 16]],
        out: &mut Vec<Option<usize>>,
    ) {
        let first: Vec<u32> = keys
            .iter()
            .map(|key| self.slots[(hash(key) >> self.shift) as usize])
            .collect();
        out.extend(keys.iter().zip(first).map(|(key, slot)| {
            if slot == 0 {
                return None;
            }
            let row = (slot - 1) as usize;
            if ids.get(row) == Some(*key) {
                Some(row)
            } else {
                self.find(ids, key)
            }
        }));
    }

    /// Heap bytes the table holds.
    pub(crate) fn bytes(&self) -> usize {
        self.slots.len() * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(count: u64, spread: impl Fn(u64) -> u128) -> Vec<[u8; 16]> {
        let mut ids: Vec<[u8; 16]> = (0..count).map(|i| spread(i).to_be_bytes()).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    #[test]
    fn every_id_is_found_at_its_row_and_others_are_not() {
        // Crafted ids with a constant low half, time-ordered-like ids and
        // dense small ids: all must spread over the table.
        let shapes: [&dyn Fn(u64) -> u128; 3] = [
            &|i| (u128::from(i) + 1) << 64 | 0x5a5a,
            &|i| (0x0190_0000_0000u128 + u128::from(i)) << 80 | u128::from(i * 7919),
            &|i| u128::from(i),
        ];
        for shape in shapes {
            let ids = ids(5000, shape);
            let table = IdTable::build(&ids).expect("fits");
            assert!(table.bytes() >= ids.len() * 4 * 3 / 2);
            assert!(table.bytes() <= IdTable::estimate(ids.len() as u64));
            for (row, id) in ids.iter().enumerate() {
                assert_eq!(table.find(&ids, id), Some(row));
            }
            let mut keys: Vec<[u8; 16]> = ids.iter().step_by(3).copied().collect();
            keys.extend((0..2000u128).map(|i| (i << 70 | 0xdead_beef).to_be_bytes()));
            let refs: Vec<&[u8; 16]> = keys.iter().collect();
            let mut batch = Vec::new();
            table.find_batch(&ids, &refs, &mut batch);
            let one: Vec<Option<usize>> = keys.iter().map(|key| table.find(&ids, key)).collect();
            let exact: Vec<Option<usize>> =
                keys.iter().map(|key| ids.binary_search(key).ok()).collect();
            assert_eq!(batch, one);
            assert_eq!(batch, exact);
            for i in 0..5000u64 {
                let absent = (u128::from(i) << 70 | 0xdead_beef).to_be_bytes();
                if ids.binary_search(&absent).is_err() {
                    assert_eq!(table.find(&ids, &absent), None);
                }
            }
        }
        let empty = IdTable::build(&[]).expect("fits");
        assert_eq!(empty.find(&[], &[0u8; 16]), None);
    }
}

//! Binary DISTINCT and GROUP BY keys (3.8, `NAMIDB_ID_FINGERPRINTS`).
//!
//! `dedup_rows` and the streamed grouping identified a row (or a group) by a
//! `String` fingerprint built per row: every node formatted its 128-bit id as
//! hyphenated hex, every integer was printed in decimal, and each value went
//! through its own temporary `String`. A `WITH DISTINCT friend` over tens of
//! thousands of rows, or a `group by (liker, person)`, spent a large share of
//! its time formatting.
//!
//! Here a key is a byte string written into one reused buffer: a tag byte per
//! value, then the raw 16 bytes of a node id, the 8 bytes of an integer, one
//! byte for a boolean, nothing for `null`. Every other value appends its
//! `String` fingerprint ([`fingerprint_into`]), length-prefixed. Each part is
//! self-delimiting (a tag fixes the width of what follows, or a length
//! prefix does), so two keys are equal exactly when the values are equal
//! under the fingerprint's equality relation: integers and floats stay
//! distinct, nodes compare by id, and so on.
//!
//! The keys live in hash sets and maps hashed with xxh3, seeded once per
//! process from the standard random state, so a lookup of a key already seen
//! allocates nothing. Where the order of groups is visible (a grouping hands
//! its groups out in ascending `String` fingerprint order), the caller still
//! sorts by the `String` fingerprint, built once per group instead of once
//! per row, so answers and their order are those of 3.7.
//!
//! `NAMIDB_ID_FINGERPRINTS=0` restores the `String` keys.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;

use super::row::Row;
use super::value::RuntimeValue;
use super::walker::fingerprint_into;

/// Environment switch; `0` / `off` / `false` restores the `String` keys.
pub const ID_FINGERPRINTS_ENV: &str = "NAMIDB_ID_FINGERPRINTS";

thread_local! {
    static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether DISTINCT and GROUP BY use binary keys.
pub fn enabled() -> bool {
    if let Some(forced) = OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off(ID_FINGERPRINTS_ENV))
}

/// Force binary keys on or off for the calling thread (`None` restores the
/// process setting), for differential tests.
pub fn set_for_tests(enabled: Option<bool>) {
    OVERRIDE.with(|cell| cell.set(enabled));
}

const TAG_NULL: u8 = 0;
const TAG_INTEGER: u8 = 1;
const TAG_NODE: u8 = 2;
const TAG_FALSE: u8 = 3;
const TAG_TRUE: u8 = 4;
const TAG_OTHER: u8 = 5;

/// Builds binary keys into reused buffers.
#[derive(Default)]
pub(crate) struct KeyWriter {
    buf: Vec<u8>,
    scratch: String,
}

impl KeyWriter {
    /// Start a new key.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.buf.clear();
    }

    /// The key written since the last [`Self::clear`].
    #[inline]
    pub(crate) fn key(&self) -> &[u8] {
        &self.buf
    }

    /// Append `value`.
    pub(crate) fn value(&mut self, value: &RuntimeValue) {
        match value {
            RuntimeValue::Null => self.buf.push(TAG_NULL),
            RuntimeValue::Integer(n) => {
                self.buf.push(TAG_INTEGER);
                self.buf.extend_from_slice(&n.to_le_bytes());
            }
            RuntimeValue::Node(node) => {
                self.buf.push(TAG_NODE);
                self.buf.extend_from_slice(node.id.as_bytes());
            }
            RuntimeValue::Bool(false) => self.buf.push(TAG_FALSE),
            RuntimeValue::Bool(true) => self.buf.push(TAG_TRUE),
            other => {
                self.scratch.clear();
                fingerprint_into(&mut self.scratch, other);
                self.buf.push(TAG_OTHER);
                self.length(self.scratch.len());
                self.buf.extend_from_slice(self.scratch.as_bytes());
            }
        }
    }

    /// Append a binding name.
    #[inline]
    pub(crate) fn name(&mut self, name: &str) {
        self.length(name.len());
        self.buf.extend_from_slice(name.as_bytes());
    }

    /// Append every binding of `row` (name and value, in name order).
    pub(crate) fn row(&mut self, row: &Row) {
        self.length(row.bindings.len());
        for (name, value) in &row.bindings {
            self.name(name);
            self.value(value);
        }
    }

    #[inline]
    fn length(&mut self, n: usize) {
        // LEB128: one byte below 128.
        let mut n = n;
        loop {
            let byte = (n & 0x7f) as u8;
            n >>= 7;
            if n == 0 {
                self.buf.push(byte);
                break;
            }
            self.buf.push(byte | 0x80);
        }
    }
}

fn seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| std::collections::hash_map::RandomState::new().hash_one(0x6b65_7973u64))
}

/// xxh3 over the key bytes, seeded per process.
#[derive(Clone, Copy)]
pub(crate) struct KeyBuildHasher {
    seed: u64,
}

impl Default for KeyBuildHasher {
    fn default() -> Self {
        Self { seed: seed() }
    }
}

impl BuildHasher for KeyBuildHasher {
    type Hasher = KeyHasher;

    fn build_hasher(&self) -> KeyHasher {
        KeyHasher {
            state: self.seed,
            seed: self.seed,
        }
    }
}

/// See [`KeyBuildHasher`].
pub(crate) struct KeyHasher {
    state: u64,
    seed: u64,
}

impl Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let h = xxhash_rust::xxh3::xxh3_64_with_seed(bytes, self.seed);
        self.state = (self.state.rotate_left(23) ^ h).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    #[inline]
    fn write_usize(&mut self, n: usize) {
        // The length prefix of a slice; xxh3 covers the length already.
        self.state ^= n as u64;
    }
}

/// A set of binary keys.
pub(crate) type KeySet = HashSet<Box<[u8]>, KeyBuildHasher>;
/// A map from binary keys.
pub(crate) type KeyMap<V> = HashMap<Box<[u8]>, V, KeyBuildHasher>;

/// Bytes one stored key costs besides its content (the box and the table
/// slot), for the working-memory meters.
pub(crate) const KEY_OVERHEAD_BYTES: usize = std::mem::size_of::<Box<[u8]>>() + 16;

#[cfg(test)]
mod tests {
    use super::*;
    use namidb_core::id::NodeId;

    fn key(values: &[RuntimeValue]) -> Vec<u8> {
        let mut w = KeyWriter::default();
        for v in values {
            w.value(v);
        }
        w.key().to_vec()
    }

    fn node(id: NodeId) -> RuntimeValue {
        crate::exec::id_chain::stub_node(id, &[])
    }

    #[test]
    fn equal_values_give_equal_keys_and_kinds_stay_apart() {
        let a = NodeId::new();
        let b = NodeId::new();
        assert_eq!(key(&[node(a)]), key(&[node(a)]));
        assert_ne!(key(&[node(a)]), key(&[node(b)]));
        assert_ne!(
            key(&[RuntimeValue::Integer(1)]),
            key(&[RuntimeValue::Float(1.0)])
        );
        assert_ne!(
            key(&[RuntimeValue::Integer(1)]),
            key(&[RuntimeValue::String("1".into())])
        );
        assert_ne!(
            key(&[RuntimeValue::Null]),
            key(&[RuntimeValue::Bool(false)])
        );
        assert_eq!(
            key(&[RuntimeValue::Float(0.0)]),
            key(&[RuntimeValue::Float(-0.0)])
        );
    }

    #[test]
    fn parts_are_self_delimiting() {
        // A string whose bytes look like a tagged integer cannot collide
        // with the integer, and two values cannot merge into one.
        let tricky = String::from_utf8(vec![TAG_INTEGER, 1, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert_ne!(
            key(&[RuntimeValue::String(tricky)]),
            key(&[RuntimeValue::Integer(1)])
        );
        assert_ne!(
            key(&[
                RuntimeValue::String("ab".into()),
                RuntimeValue::String("c".into())
            ]),
            key(&[
                RuntimeValue::String("a".into()),
                RuntimeValue::String("bc".into())
            ])
        );
        let mut w = KeyWriter::default();
        w.name("ab");
        w.value(&RuntimeValue::Null);
        let first = w.key().to_vec();
        w.clear();
        w.name("a");
        w.value(&RuntimeValue::Null);
        assert_ne!(first, w.key());
    }

    #[test]
    fn a_key_already_in_the_set_is_found_by_slice() {
        let mut set = KeySet::default();
        let k = key(&[RuntimeValue::Integer(7), RuntimeValue::Null]);
        assert!(set.insert(k.clone().into_boxed_slice()));
        assert!(set.contains(k.as_slice()));
        assert!(!set.contains(key(&[RuntimeValue::Integer(8)]).as_slice()));
    }
}

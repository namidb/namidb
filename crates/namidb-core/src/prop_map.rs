//! Property maps with interned keys.
//!
//! 3.7 introduced [`PropMap`] for the property map of a query's node value;
//! 3.8 moves it here so the storage layer's node views (and the node-view
//! cache that keeps them) use the same compact layout.
//!
//! A node's properties used to be a `BTreeMap<String, Value>`: one `String`
//! per property key and the map's tree nodes (a leaf has room for eleven
//! entries however few the node has), although the keys are the same few
//! names for every node of a label. [`PropMap`] keeps the entries in one
//! vector sorted by key string, and each key is a [`PropKey`]: a property
//! name handed out by a process-wide, append-only interner, so a key costs
//! no allocation and no reference count. A name the interner does not take
//! (it is full, the name is long, or interning is switched off) is kept as
//! an owned string, as before.
//!
//! The map behaves exactly as the `BTreeMap` it replaces: iteration, `Debug`,
//! equality, hashing and ordering all go by key string (never by where a key
//! was interned), a key appears at most once, and an insert of a present key
//! replaces its value and keeps the key.
//!
//! `NAMIDB_PROPERTY_KEY_INTERNING=0` keeps every key as an owned string (the
//! map is still one sorted vector); answers are the same either way.

use std::borrow::Borrow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashSet};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::{OnceLock, RwLock};

/// The most names the process-wide interner takes.
pub const INTERNED_NAMES_MAX: usize = 65_536;
/// The longest name the interner takes, in bytes.
pub const INTERNED_NAME_BYTES_MAX: usize = 256;
/// The most bytes of names the process-wide interner keeps in all.
pub const INTERNED_TOTAL_BYTES_MAX: usize = 4 << 20;
/// The most names one thread remembers in front of the shared interner
/// (cleared and refilled past it).
const LOCAL_NAMES_MAX: usize = 4096;

/// An append-only set of property names, each kept once for the life of the
/// process and handed out as `&'static str`. Bounded by name count, name
/// length and total bytes; past a bound [`Interner::intern`] answers `None`.
pub struct Interner {
    max_names: usize,
    max_name_bytes: usize,
    max_total_bytes: usize,
    state: RwLock<InternerState>,
}

#[derive(Default)]
struct InternerState {
    names: HashSet<&'static str, BuildHasherDefault<KeyHasher>>,
    bytes: usize,
}

impl Interner {
    pub fn new(max_names: usize, max_name_bytes: usize, max_total_bytes: usize) -> Self {
        Interner {
            max_names,
            max_name_bytes,
            max_total_bytes,
            state: RwLock::new(InternerState::default()),
        }
    }

    /// The interned copy of `name`, or `None` when the interner does not
    /// take it.
    pub fn intern(&self, name: &str) -> Option<&'static str> {
        if name.len() > self.max_name_bytes {
            return None;
        }
        {
            let state = self.state.read().unwrap_or_else(|e| e.into_inner());
            if let Some(found) = state.names.get(name) {
                return Some(found);
            }
            if state.names.len() >= self.max_names {
                return None;
            }
        }
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = state.names.get(name) {
            return Some(found);
        }
        if state.names.len() >= self.max_names
            || state.bytes.saturating_add(name.len()) > self.max_total_bytes
        {
            return None;
        }
        let kept: &'static str = Box::leak(name.to_owned().into_boxed_str());
        state.names.insert(kept);
        state.bytes += name.len();
        Some(kept)
    }

    /// How many names are interned.
    pub fn len(&self) -> usize {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .names
            .len()
    }

    /// `true` when no name is interned.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes of interned names.
    pub fn bytes(&self) -> usize {
        self.state.read().unwrap_or_else(|e| e.into_inner()).bytes
    }
}

impl std::fmt::Debug for Interner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Interner")
            .field("names", &self.len())
            .field("bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}

/// The process-wide property-name interner.
pub fn global_interner() -> &'static Interner {
    static GLOBAL: OnceLock<Interner> = OnceLock::new();
    GLOBAL.get_or_init(|| {
        Interner::new(
            INTERNED_NAMES_MAX,
            INTERNED_NAME_BYTES_MAX,
            INTERNED_TOTAL_BYTES_MAX,
        )
    })
}

/// `NAMIDB_PROPERTY_KEY_INTERNING=0` keeps every node property key as an
/// owned string.
pub fn interning_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("NAMIDB_PROPERTY_KEY_INTERNING")
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "off" | "no")
        )
    })
}

/// Slots of the per-thread table of recently interned names (two ways per
/// set: a name may sit in its slot or in the neighbouring one).
const RECENT_SLOTS: usize = 256;

thread_local! {
    /// The names this thread already took from the global interner, so a
    /// repeated name costs a hash lookup and no shared lock.
    static LOCAL: RefCell<HashSet<&'static str, BuildHasherDefault<KeyHasher>>> =
        RefCell::new(HashSet::default());
    /// A small two-way table in front of `LOCAL`, indexed by a hash of a
    /// name's length and end bytes: a statement's nodes repeat the same few
    /// keys, so most lookups end in one or two comparisons of the name.
    static RECENT: [Cell<Option<&'static str>>; RECENT_SLOTS] =
        const { [const { Cell::new(None) }; RECENT_SLOTS] };
}

#[inline]
fn recent_slot(name: &str) -> usize {
    let bytes = name.as_bytes();
    let mut head = [0u8; 8];
    let mut tail = [0u8; 8];
    let n = bytes.len().min(8);
    head[..n].copy_from_slice(&bytes[..n]);
    tail[..n].copy_from_slice(&bytes[bytes.len() - n..]);
    let word =
        u64::from_le_bytes(head) ^ u64::from_le_bytes(tail).rotate_left(29) ^ bytes.len() as u64;
    (word.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize % RECENT_SLOTS
}

/// The interned copy of `name` from the process-wide interner (through the
/// calling thread's memos), or `None`.
fn intern_global(name: &str) -> Option<&'static str> {
    if !interning_enabled() || name.len() > INTERNED_NAME_BYTES_MAX {
        return None;
    }
    let slot = recent_slot(name);
    let hit = RECENT
        .try_with(|recent| {
            [slot, slot ^ 1]
                .into_iter()
                .find_map(|i| recent[i].get().filter(|kept| *kept == name))
        })
        .ok()
        .flatten();
    if hit.is_some() {
        return hit;
    }
    let found = intern_local(name)?;
    let _ = RECENT.try_with(|recent| {
        recent[slot ^ 1].set(recent[slot].get());
        recent[slot].set(Some(found));
    });
    Some(found)
}

/// [`intern_global`] past the direct-mapped table.
fn intern_local(name: &str) -> Option<&'static str> {
    let local = LOCAL
        .try_with(|local| local.borrow().get(name).copied())
        .ok()
        .flatten();
    if local.is_some() {
        return local;
    }
    let found = global_interner().intern(name)?;
    let _ = LOCAL.try_with(|local| {
        let mut local = local.borrow_mut();
        if local.len() >= LOCAL_NAMES_MAX {
            local.clear();
        }
        local.insert(found);
    });
    Some(found)
}

/// A cheap multiplicative hash for short names (FxHash-style): the interner's
/// sets only ever hold property names.
#[derive(Debug, Default)]
pub struct KeyHasher(u64);

impl Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0xf135_7aea_2e62_a9c5;
        let (chunks, rest) = bytes.as_chunks::<8>();
        for chunk in chunks {
            let word = u64::from_le_bytes(*chunk);
            self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(K);
        }
        if !rest.is_empty() {
            let mut word = [0u8; 8];
            word[..rest.len()].copy_from_slice(rest);
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(word)).wrapping_mul(K);
        }
    }

    #[inline]
    fn write_u8(&mut self, byte: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(byte)).wrapping_mul(0xf135_7aea_2e62_a9c5);
    }

    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.0 = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0xf135_7aea_2e62_a9c5);
    }
}

/// A property name: interned (no allocation of its own) or, when the
/// interner does not take it, an owned string. Compares, hashes and orders
/// as its string.
#[derive(Clone)]
pub struct PropKey(KeyRepr);

#[derive(Clone)]
enum KeyRepr {
    Interned(&'static str),
    /// Boxed twice so the key stays two words (the interned variant's
    /// non-null pointer is the niche that tells the two apart): owned keys
    /// are rare, every map entry pays for the key's size.
    Owned(Box<Box<str>>),
}

// 3.8: two words, so a map entry is the key plus a 32-byte value.
const _: () = assert!(std::mem::size_of::<PropKey>() == 2 * std::mem::size_of::<usize>());

impl PropKey {
    /// The key for `name`, interned when the process-wide interner takes it.
    #[inline]
    pub fn new(name: &str) -> Self {
        match intern_global(name) {
            Some(interned) => PropKey(KeyRepr::Interned(interned)),
            None => PropKey(KeyRepr::Owned(Box::new(name.into()))),
        }
    }

    /// [`PropKey::new`] for an owned name: kept as it is when not interned.
    #[inline]
    pub fn from_string(name: String) -> Self {
        match intern_global(&name) {
            Some(interned) => PropKey(KeyRepr::Interned(interned)),
            None => PropKey(KeyRepr::Owned(Box::new(name.into_boxed_str()))),
        }
    }

    /// The key for `name` from `interner` (owned when it does not take it).
    pub fn with_interner(interner: &Interner, name: &str) -> Self {
        match interner.intern(name) {
            Some(interned) => PropKey(KeyRepr::Interned(interned)),
            None => PropKey(KeyRepr::Owned(Box::new(name.into()))),
        }
    }

    /// An owned key that is never interned.
    pub fn owned(name: &str) -> Self {
        PropKey(KeyRepr::Owned(Box::new(name.into())))
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        match &self.0 {
            KeyRepr::Interned(s) => s,
            KeyRepr::Owned(s) => s,
        }
    }

    /// `true` when the key is interned (owns no heap of its own).
    #[inline]
    pub fn is_interned(&self) -> bool {
        matches!(self.0, KeyRepr::Interned(_))
    }

    /// Heap bytes the key owns itself (0 when interned; the name and, since
    /// 3.8, the box that keeps the key two words wide).
    #[inline]
    pub fn owned_len(&self) -> usize {
        match &self.0 {
            KeyRepr::Interned(_) => 0,
            KeyRepr::Owned(s) => s.len() + std::mem::size_of::<Box<str>>(),
        }
    }
}

impl std::ops::Deref for PropKey {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for PropKey {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Borrow<str> for PropKey {
    #[inline]
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq for PropKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = (self.as_str(), other.as_str());
        std::ptr::eq(a, b) || a == b
    }
}

impl Eq for PropKey {}

impl PartialOrd for PropKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PropKey {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl Hash for PropKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_str().hash(state)
    }
}

impl std::fmt::Debug for PropKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

impl std::fmt::Display for PropKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<&str> for PropKey {
    #[inline]
    fn from(name: &str) -> Self {
        PropKey::new(name)
    }
}

impl From<&String> for PropKey {
    #[inline]
    fn from(name: &String) -> Self {
        PropKey::new(name)
    }
}

impl From<String> for PropKey {
    #[inline]
    fn from(name: String) -> Self {
        PropKey::from_string(name)
    }
}

impl From<PropKey> for String {
    fn from(key: PropKey) -> Self {
        match key.0 {
            KeyRepr::Interned(s) => s.to_owned(),
            KeyRepr::Owned(s) => (*s).into_string(),
        }
    }
}

/// A property lookup by name, for code that reads either a node's
/// [`PropMap`] or a relationship's `BTreeMap`.
pub trait PropLookup<V> {
    fn lookup(&self, key: &str) -> Option<&V>;
}

impl<V> PropLookup<V> for PropMap<V> {
    #[inline]
    fn lookup(&self, key: &str) -> Option<&V> {
        self.get(key)
    }
}

impl<V> PropLookup<V> for BTreeMap<String, V> {
    #[inline]
    fn lookup(&self, key: &str) -> Option<&V> {
        self.get(key)
    }
}

/// A map from property name to value: one vector of entries sorted by key
/// string, keys unique. The API is the subset of `BTreeMap<String, V>` that
/// node values use, with the same results.
pub struct PropMap<V> {
    entries: Vec<(PropKey, V)>,
}

impl<V: Clone> Clone for PropMap<V> {
    /// A copy with the same room as the original, so the memory accounting
    /// (which weighs the vector by capacity) sizes a copy as its original.
    fn clone(&self) -> Self {
        let mut entries = Vec::with_capacity(self.entries.capacity());
        entries.extend(self.entries.iter().cloned());
        PropMap { entries }
    }
}

impl<V> Default for PropMap<V> {
    #[inline]
    fn default() -> Self {
        PropMap {
            entries: Vec::new(),
        }
    }
}

impl<V> PropMap<V> {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty map with room for `capacity` entries.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        PropMap {
            entries: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Entries the vector has room for (memory accounting).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    /// Drop spare room (a map kept for long, like a cached node view).
    #[inline]
    pub fn shrink_to_fit(&mut self) {
        self.entries.shrink_to_fit();
    }

    /// The entries, in key order.
    #[inline]
    pub fn entries(&self) -> &[(PropKey, V)] {
        &self.entries
    }

    #[inline]
    fn position(&self, key: &str) -> Result<usize, usize> {
        self.entries.binary_search_by(|(k, _)| k.as_str().cmp(key))
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<&V> {
        self.position(key).ok().map(|i| &self.entries[i].1)
    }

    /// The entry of `key`, with the key as it is kept (interned or owned),
    /// so a copy into another map need not intern it again.
    #[inline]
    pub fn get_entry(&self, key: &str) -> Option<&(PropKey, V)> {
        self.position(key).ok().map(|i| &self.entries[i])
    }

    /// The entries, in key order, keys as they are kept.
    #[inline]
    pub fn into_entries(self) -> std::vec::IntoIter<(PropKey, V)> {
        self.entries.into_iter()
    }

    #[inline]
    pub fn get_key_value(&self, key: &str) -> Option<(&str, &V)> {
        self.position(key).ok().map(|i| {
            let (k, v) = &self.entries[i];
            (k.as_str(), v)
        })
    }

    #[inline]
    pub fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        match self.position(key) {
            Ok(i) => Some(&mut self.entries[i].1),
            Err(_) => None,
        }
    }

    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.position(key).is_ok()
    }

    /// Insert or replace; a present key keeps its key and gets the new value,
    /// whose old value is returned (as `BTreeMap::insert`).
    pub fn insert(&mut self, key: String, value: V) -> Option<V> {
        match self.position(&key) {
            Ok(i) => Some(std::mem::replace(&mut self.entries[i].1, value)),
            Err(i) => {
                self.entries.insert(i, (PropKey::from_string(key), value));
                None
            }
        }
    }

    /// [`Self::insert`] with a key already made.
    pub fn insert_key(&mut self, key: PropKey, value: V) -> Option<V> {
        match self.position(key.as_str()) {
            Ok(i) => Some(std::mem::replace(&mut self.entries[i].1, value)),
            Err(i) => {
                self.entries.insert(i, (key, value));
                None
            }
        }
    }

    pub fn remove(&mut self, key: &str) -> Option<V> {
        match self.position(key) {
            Ok(i) => Some(self.entries.remove(i).1),
            Err(_) => None,
        }
    }

    pub fn remove_entry(&mut self, key: &str) -> Option<(String, V)> {
        match self.position(key) {
            Ok(i) => {
                let (k, v) = self.entries.remove(i);
                Some((k.into(), v))
            }
            Err(_) => None,
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Keep the entries `keep` accepts.
    pub fn retain(&mut self, mut keep: impl FnMut(&str, &mut V) -> bool) {
        self.entries.retain_mut(|(k, v)| keep(k.as_str(), v));
    }

    /// Append an entry whose key sorts after every present key (a caller
    /// walking a sorted source). Debug builds check the order.
    #[inline]
    pub fn push_sorted(&mut self, key: PropKey, value: V) {
        debug_assert!(
            self.entries
                .last()
                .is_none_or(|(last, _)| last.as_str() < key.as_str()),
            "PropMap::push_sorted out of order"
        );
        self.entries.push((key, value));
    }

    #[inline]
    pub fn iter(&self) -> Iter<'_, V> {
        Iter(self.entries.iter())
    }

    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, V> {
        IterMut(self.entries.iter_mut())
    }

    #[inline]
    pub fn keys(&self) -> Keys<'_, V> {
        Keys(self.entries.iter())
    }

    #[inline]
    pub fn values(&self) -> Values<'_, V> {
        Values(self.entries.iter())
    }

    #[inline]
    pub fn values_mut(&mut self) -> ValuesMut<'_, V> {
        ValuesMut(self.entries.iter_mut())
    }

    pub fn into_keys(self) -> impl Iterator<Item = String> {
        self.entries.into_iter().map(|(k, _)| k.into())
    }

    pub fn into_values(self) -> impl Iterator<Item = V> {
        self.entries.into_iter().map(|(_, v)| v)
    }

    pub fn first_key_value(&self) -> Option<(&str, &V)> {
        self.entries.first().map(|(k, v)| (k.as_str(), v))
    }

    pub fn last_key_value(&self) -> Option<(&str, &V)> {
        self.entries.last().map(|(k, v)| (k.as_str(), v))
    }

    /// The entries as a `BTreeMap` (a user map built from a node).
    pub fn to_btree_map(&self) -> BTreeMap<String, V>
    where
        V: Clone,
    {
        self.iter()
            .map(|(k, v)| (k.to_owned(), v.clone()))
            .collect()
    }

    /// Build from entries in any order; a repeated key keeps the last value
    /// (as `BTreeMap`'s `FromIterator`).
    fn from_entries(mut entries: Vec<(PropKey, V)>) -> Self {
        if entries
            .windows(2)
            .any(|w| w[0].0.as_str() >= w[1].0.as_str())
        {
            // Stable, so equal keys stay in input order; keep the last.
            entries.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()));
            let mut deduped: Vec<(PropKey, V)> = Vec::with_capacity(entries.len());
            for entry in entries {
                match deduped.last_mut() {
                    Some(last) if last.0.as_str() == entry.0.as_str() => *last = entry,
                    _ => deduped.push(entry),
                }
            }
            entries = deduped;
        }
        PropMap { entries }
    }
}

impl<V> std::ops::Index<&str> for PropMap<V> {
    type Output = V;
    fn index(&self, key: &str) -> &V {
        self.get(key).expect("no entry found for key")
    }
}

impl<V: PartialEq> PartialEq for PropMap<V> {
    fn eq(&self, other: &Self) -> bool {
        self.entries.len() == other.entries.len()
            && self
                .entries
                .iter()
                .zip(&other.entries)
                .all(|((ka, va), (kb, vb))| ka == kb && va == vb)
    }
}

impl<V: Eq> Eq for PropMap<V> {}

impl<V: PartialEq> PartialEq<BTreeMap<String, V>> for PropMap<V> {
    fn eq(&self, other: &BTreeMap<String, V>) -> bool {
        self.len() == other.len()
            && self
                .iter()
                .zip(other.iter())
                .all(|((ka, va), (kb, vb))| ka == kb.as_str() && va == vb)
    }
}

impl<V: PartialOrd> PartialOrd for PropMap<V> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.iter().partial_cmp(other.iter())
    }
}

impl<V: Ord> Ord for PropMap<V> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.iter().cmp(other.iter())
    }
}

impl<V: Hash> Hash for PropMap<V> {
    /// As `BTreeMap`: the length, then every entry in key order.
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize(self.len());
        for (k, v) in self.iter() {
            k.hash(state);
            v.hash(state);
        }
    }
}

impl<V: std::fmt::Debug> std::fmt::Debug for PropMap<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<V> From<BTreeMap<String, V>> for PropMap<V> {
    fn from(map: BTreeMap<String, V>) -> Self {
        let mut out = PropMap::with_capacity(map.len());
        for (k, v) in map {
            out.entries.push((PropKey::from_string(k), v));
        }
        out
    }
}

impl<V> From<PropMap<V>> for BTreeMap<String, V> {
    fn from(map: PropMap<V>) -> Self {
        map.into_iter().collect()
    }
}

impl<V, const N: usize> From<[(String, V); N]> for PropMap<V> {
    fn from(entries: [(String, V); N]) -> Self {
        entries.into_iter().collect()
    }
}

impl<V> FromIterator<(String, V)> for PropMap<V> {
    fn from_iter<I: IntoIterator<Item = (String, V)>>(iter: I) -> Self {
        PropMap::from_entries(
            iter.into_iter()
                .map(|(k, v)| (PropKey::from_string(k), v))
                .collect(),
        )
    }
}

impl<'a, V> FromIterator<(&'a str, V)> for PropMap<V> {
    fn from_iter<I: IntoIterator<Item = (&'a str, V)>>(iter: I) -> Self {
        PropMap::from_entries(
            iter.into_iter()
                .map(|(k, v)| (PropKey::new(k), v))
                .collect(),
        )
    }
}

impl<V> FromIterator<(PropKey, V)> for PropMap<V> {
    fn from_iter<I: IntoIterator<Item = (PropKey, V)>>(iter: I) -> Self {
        PropMap::from_entries(iter.into_iter().collect())
    }
}

impl<V> Extend<(String, V)> for PropMap<V> {
    fn extend<I: IntoIterator<Item = (String, V)>>(&mut self, iter: I) {
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

impl<'a, V> Extend<(&'a str, V)> for PropMap<V> {
    fn extend<I: IntoIterator<Item = (&'a str, V)>>(&mut self, iter: I) {
        for (k, v) in iter {
            self.insert_key(PropKey::new(k), v);
        }
    }
}

impl<V> IntoIterator for PropMap<V> {
    type Item = (String, V);
    type IntoIter = IntoIter<V>;
    fn into_iter(self) -> IntoIter<V> {
        IntoIter(self.entries.into_iter())
    }
}

impl<'a, V> IntoIterator for &'a PropMap<V> {
    type Item = (&'a str, &'a V);
    type IntoIter = Iter<'a, V>;
    fn into_iter(self) -> Iter<'a, V> {
        self.iter()
    }
}

impl<'a, V> IntoIterator for &'a mut PropMap<V> {
    type Item = (&'a str, &'a mut V);
    type IntoIter = IterMut<'a, V>;
    fn into_iter(self) -> IterMut<'a, V> {
        self.iter_mut()
    }
}

macro_rules! entry_iter {
    ($name:ident, $inner:ty, $item:ty, |$e:ident| $map:expr) => {
        #[derive(Debug)]
        pub struct $name<'a, V>($inner);

        impl<'a, V> Iterator for $name<'a, V> {
            type Item = $item;
            #[inline]
            fn next(&mut self) -> Option<$item> {
                self.0.next().map(|$e| $map)
            }
            #[inline]
            fn size_hint(&self) -> (usize, Option<usize>) {
                self.0.size_hint()
            }
        }

        impl<'a, V> DoubleEndedIterator for $name<'a, V> {
            #[inline]
            fn next_back(&mut self) -> Option<$item> {
                self.0.next_back().map(|$e| $map)
            }
        }

        impl<'a, V> ExactSizeIterator for $name<'a, V> {}
    };
}

entry_iter!(
    Iter,
    std::slice::Iter<'a, (PropKey, V)>,
    (&'a str, &'a V),
    |e| (e.0.as_str(), &e.1)
);
entry_iter!(
    IterMut,
    std::slice::IterMut<'a, (PropKey, V)>,
    (&'a str, &'a mut V),
    |e| (e.0.as_str(), &mut e.1)
);
entry_iter!(Keys, std::slice::Iter<'a, (PropKey, V)>, &'a str, |e| e
    .0
    .as_str());
entry_iter!(Values, std::slice::Iter<'a, (PropKey, V)>, &'a V, |e| &e.1);
entry_iter!(
    ValuesMut,
    std::slice::IterMut<'a, (PropKey, V)>,
    &'a mut V,
    |e| &mut e.1
);

/// Owned iteration, in key order, as `(String, V)`.
#[derive(Debug)]
pub struct IntoIter<V>(std::vec::IntoIter<(PropKey, V)>);

impl<V> Iterator for IntoIter<V> {
    type Item = (String, V);
    #[inline]
    fn next(&mut self) -> Option<(String, V)> {
        self.0.next().map(|(k, v)| (k.into(), v))
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl<V> DoubleEndedIterator for IntoIter<V> {
    #[inline]
    fn next_back(&mut self) -> Option<(String, V)> {
        self.0.next_back().map(|(k, v)| (k.into(), v))
    }
}

impl<V> ExactSizeIterator for IntoIter<V> {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::hash_map::DefaultHasher;

    fn hash_of<T: Hash>(value: &T) -> u64 {
        let mut h = DefaultHasher::new();
        value.hash(&mut h);
        h.finish()
    }

    /// A small deterministic generator (no external crate state).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    const NAMES: &[&str] = &[
        "",
        "a",
        "b",
        "aa",
        "ab",
        "id",
        "name",
        "Name",
        "firstName",
        "lastName",
        "creationDate",
        "content",
        "imageFile",
        "é",
        "zz",
        "z",
        "a\u{0}",
        "length",
    ];

    fn check_same(ours: &PropMap<i64>, reference: &BTreeMap<String, i64>) {
        assert_eq!(ours.len(), reference.len());
        assert_eq!(ours.is_empty(), reference.is_empty());
        let a: Vec<(String, i64)> = ours.iter().map(|(k, v)| (k.to_owned(), *v)).collect();
        let b: Vec<(String, i64)> = reference.iter().map(|(k, v)| (k.clone(), *v)).collect();
        assert_eq!(a, b);
        assert_eq!(
            ours.keys().collect::<Vec<_>>(),
            reference.keys().map(String::as_str).collect::<Vec<_>>()
        );
        assert_eq!(
            ours.values().collect::<Vec<_>>(),
            reference.values().collect::<Vec<_>>()
        );
        assert_eq!(
            ours.iter().rev().map(|(k, _)| k).collect::<Vec<_>>(),
            reference
                .keys()
                .rev()
                .map(String::as_str)
                .collect::<Vec<_>>()
        );
        assert_eq!(format!("{ours:?}"), format!("{reference:?}"));
        assert_eq!(hash_of(ours), hash_of(reference));
        assert!(*ours == *reference);
        assert_eq!(ours.clone().into_iter().collect::<Vec<_>>(), b);
        assert_eq!(BTreeMap::from(ours.clone()), *reference);
        assert_eq!(ours.to_btree_map(), *reference);
        for name in NAMES {
            assert_eq!(ours.get(name), reference.get(*name), "get {name:?}");
            assert_eq!(ours.contains_key(name), reference.contains_key(*name));
        }
    }

    /// Random inserts (repeated keys included), removals, `get_mut`,
    /// `retain` and `extend` against a `BTreeMap`: the same contents, order,
    /// `Debug`, hash and equality after every step; `Ord` agrees too.
    #[test]
    fn randomized_against_btreemap() {
        for seed in 0..64u64 {
            let mut rng = Lcg(seed.wrapping_mul(0x9e37_79b9) + 1);
            let mut ours: PropMap<i64> = PropMap::new();
            let mut reference: BTreeMap<String, i64> = BTreeMap::new();
            let mut snapshots: Vec<(PropMap<i64>, BTreeMap<String, i64>)> = Vec::new();
            for step in 0..200 {
                let name = NAMES[rng.below(NAMES.len() as u64) as usize];
                let value = rng.below(7) as i64;
                match rng.below(10) {
                    0..=4 => {
                        // Alternate key sources: interned, owned, String.
                        let key: PropKey = match step % 3 {
                            0 => PropKey::new(name),
                            1 => PropKey::owned(name),
                            _ => PropKey::from_string(name.to_string()),
                        };
                        assert_eq!(
                            ours.insert_key(key, value),
                            reference.insert(name.into(), value)
                        );
                    }
                    5 | 6 => assert_eq!(ours.remove(name), reference.remove(name)),
                    7 => {
                        if let Some(v) = ours.get_mut(name) {
                            *v += 10;
                        }
                        if let Some(v) = reference.get_mut(name) {
                            *v += 10;
                        }
                    }
                    8 => {
                        let cut = rng.below(5) as i64;
                        ours.retain(|_, v| *v != cut);
                        reference.retain(|_, v| *v != cut);
                    }
                    _ => {
                        let batch: Vec<(String, i64)> = (0..rng.below(4))
                            .map(|_| {
                                (
                                    NAMES[rng.below(NAMES.len() as u64) as usize].to_string(),
                                    rng.below(7) as i64,
                                )
                            })
                            .collect();
                        ours.extend(batch.clone());
                        reference.extend(batch);
                    }
                }
                check_same(&ours, &reference);
                if step % 25 == 0 {
                    snapshots.push((ours.clone(), reference.clone()));
                }
            }
            for (a, ra) in &snapshots {
                for (b, rb) in &snapshots {
                    assert_eq!(a.cmp(b), ra.cmp(rb));
                    assert_eq!(a.partial_cmp(b), ra.partial_cmp(rb));
                    assert_eq!(a == b, ra == rb);
                }
            }
        }
    }

    /// `FromIterator` sorts by key string and keeps the last of a repeated
    /// key, as `BTreeMap`'s.
    #[test]
    fn collect_keeps_the_last_of_a_repeated_key() {
        let input = vec![
            ("b".to_string(), 1),
            ("a".to_string(), 2),
            ("b".to_string(), 3),
            ("c".to_string(), 4),
            ("a".to_string(), 5),
        ];
        let ours: PropMap<i64> = input.clone().into_iter().collect();
        let reference: BTreeMap<String, i64> = input.into_iter().collect();
        check_same(&ours, &reference);
        assert_eq!(ours.get("a"), Some(&5));
        let from_strs: PropMap<i64> = [("z", 1), ("y", 2), ("z", 3)].into_iter().collect();
        assert_eq!(
            from_strs.iter().collect::<Vec<_>>(),
            vec![("y", &2), ("z", &3)]
        );
        let from_btree = PropMap::from(reference.clone());
        check_same(&from_btree, &reference);
    }

    /// Order, equality and hashing go by key string, never by whether or
    /// where a key was interned.
    #[test]
    fn interned_and_owned_keys_compare_by_string() {
        let interned = PropKey::new("name");
        let owned = PropKey::owned("name");
        assert!(!owned.is_interned());
        assert_eq!(interned, owned);
        assert_eq!(hash_of(&interned), hash_of(&owned));
        assert_eq!(hash_of(&interned), hash_of(&"name"));
        assert_eq!(interned.cmp(&owned), std::cmp::Ordering::Equal);
        assert!(PropKey::owned("a") < PropKey::new("b"));
        let mut a: PropMap<i64> = PropMap::new();
        a.insert_key(PropKey::owned("x"), 1);
        a.insert_key(PropKey::new("y"), 2);
        let mut b: PropMap<i64> = PropMap::new();
        b.insert_key(PropKey::new("y"), 2);
        b.insert_key(PropKey::owned("x"), 1);
        assert_eq!(a, b);
        assert_eq!(hash_of(&a), hash_of(&b));
        // An insert of a present key keeps the key, replaces the value.
        assert_eq!(a.insert("x".to_string(), 9), Some(1));
        assert_eq!(a["x"], 9);
        assert_eq!(String::from(PropKey::new("k")), "k");
        assert_eq!(String::from(PropKey::owned("k")), "k");
    }

    /// The same name is interned once and shared; two names never share.
    #[test]
    fn the_interner_shares_one_copy_per_name() {
        let interner = Interner::new(8, 16, 1024);
        let a = interner.intern("creationDate").unwrap();
        let b = interner.intern(&String::from("creationDate")).unwrap();
        assert!(std::ptr::eq(a, b));
        let c = interner.intern("content").unwrap();
        assert!(!std::ptr::eq(a, c));
        assert_eq!(interner.len(), 2);
        assert_eq!(interner.bytes(), "creationDate".len() + "content".len());
        if interning_enabled() {
            let x = PropKey::new("shared-across-calls");
            let y = PropKey::from_string("shared-across-calls".to_string());
            assert!(x.is_interned() && y.is_interned());
            assert!(std::ptr::eq(x.as_str(), y.as_str()));
            // From another thread too (its own memo, the same global copy).
            let ptr = x.as_str().as_ptr() as usize;
            let other = std::thread::spawn(|| PropKey::new("shared-across-calls"))
                .join()
                .unwrap();
            assert_eq!(other.as_str().as_ptr() as usize, ptr);
        }
    }

    /// Past its bounds (names, name length, total bytes) the interner
    /// answers `None` and keys fall back to owned strings, still found, equal
    /// and ordered as before.
    #[test]
    fn the_interner_falls_back_to_owned_keys_past_its_bounds() {
        let interner = Interner::new(3, 8, 1024);
        let mut keys: Vec<PropKey> = ["k0", "k1", "k2", "k3", "k4"]
            .iter()
            .map(|n| PropKey::with_interner(&interner, n))
            .collect();
        assert_eq!(
            keys.iter().map(PropKey::is_interned).collect::<Vec<_>>(),
            vec![true, true, true, false, false]
        );
        assert_eq!(interner.len(), 3);
        // A name taken before the cap is still shared after it.
        assert!(PropKey::with_interner(&interner, "k1").is_interned());
        // Too long a name is never taken.
        assert!(!PropKey::with_interner(&interner, "longer-than-8").is_interned());
        // Total bytes bound.
        let small = Interner::new(100, 100, 5);
        assert!(small.intern("abc").is_some());
        assert!(small.intern("defg").is_none());
        assert!(small.intern("de").is_some());
        keys.reverse();
        let map: PropMap<i64> = keys
            .into_iter()
            .enumerate()
            .map(|(i, k)| (k, i as i64))
            .collect();
        assert_eq!(
            map.keys().collect::<Vec<_>>(),
            vec!["k0", "k1", "k2", "k3", "k4"]
        );
        assert_eq!(map.get("k3"), Some(&1));
        assert_eq!(
            map.entries()
                .iter()
                .map(|(k, _)| k.owned_len())
                .sum::<usize>(),
            // Two owned two-byte names, each in its own box.
            4 + 2 * std::mem::size_of::<Box<str>>()
        );
    }

    #[test]
    fn push_sorted_and_removal() {
        let mut map: PropMap<i64> = PropMap::with_capacity(3);
        map.push_sorted(PropKey::new("a"), 1);
        map.push_sorted(PropKey::new("b"), 2);
        map.push_sorted(PropKey::new("c"), 3);
        assert_eq!(map.capacity(), 3);
        map.insert("d".to_string(), 4);
        assert_eq!(map.clone().capacity(), map.capacity());
        assert_eq!(map.remove("d"), Some(4));
        assert_eq!(map.remove("b"), Some(2));
        assert_eq!(map.remove("b"), None);
        assert_eq!(map.remove_entry("c"), Some(("c".to_string(), 3)));
        assert_eq!(map.first_key_value(), Some(("a", &1)));
        assert_eq!(map.last_key_value(), Some(("a", &1)));
        for (_, v) in &mut map {
            *v = 7;
        }
        assert_eq!(map.values_mut().map(|v| *v).collect::<Vec<_>>(), vec![7]);
        map.clear();
        assert!(map.is_empty());
    }
}

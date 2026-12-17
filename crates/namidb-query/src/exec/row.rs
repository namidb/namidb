//! Row type carried by the tree-walking executor.
//!
//! 3.7: a row's bindings are a small vector sorted by name ([`Bindings`])
//! instead of a `BTreeMap<String, RuntimeValue>`. Names are shared
//! ([`Name`]): copying a row copies one vector and no string, where the map
//! allocated its tree nodes and every key again. Iteration, `Debug` output
//! and equality are those of the map (ascending name order), so results and
//! DISTINCT order do not change. The row also remembers the heap estimate of
//! its bindings once the working-memory accounting has computed it
//! ([`Bindings::cached_heap`]), and keeps it current through `insert` and
//! `remove`, so an operator boundary does not walk every row again.

use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::value::RuntimeValue;

// ───────────────────────────── names ─────────────────────────────

/// A binding name: an immutable string shared by every row that binds it.
///
/// Names that come from statements are interned for the life of the process
/// (up to [`INTERN_MAX_BYTES`] in total), so copying one is a pointer copy
/// with no reference count; past that bound a name is a reference-counted
/// `Arc<str>`. Compares, orders and hashes as its text.
#[derive(Clone)]
pub struct Name(Repr);

#[derive(Clone)]
enum Repr {
    Static(&'static str),
    Shared(Arc<str>),
}

/// Bytes of interned names a process keeps at most. Binding names come
/// from statement text, so a workload has a few hundred; a client sending
/// endless distinct names gets reference-counted ones past this bound.
const INTERN_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Names a thread remembers in front of the shared table.
const LOCAL_INTERN_MAX: usize = 4096;

#[derive(Default, Clone, Copy)]
struct NameHasher(u64);

impl std::hash::Hasher for NameHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            let word = u64::from_le_bytes(*word);
            h = (h.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        for &byte in rest {
            h = (h.rotate_left(5) ^ u64::from(byte)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u8(&mut self, byte: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(byte)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type NameSet = std::collections::HashSet<&'static str, std::hash::BuildHasherDefault<NameHasher>>;

struct Interned {
    names: NameSet,
    bytes: usize,
}

fn shared_table() -> &'static std::sync::Mutex<Interned> {
    static TABLE: std::sync::OnceLock<std::sync::Mutex<Interned>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        std::sync::Mutex::new(Interned {
            names: NameSet::default(),
            bytes: 0,
        })
    })
}

thread_local! {
    static LOCAL: std::cell::RefCell<NameSet> = std::cell::RefCell::new(NameSet::default());
}

/// The interned copy of `text`, or `None` once the process holds
/// [`INTERN_MAX_BYTES`] of names and `text` is not among them.
fn intern(text: &str) -> Option<&'static str> {
    let local = LOCAL.with(|set| set.borrow().get(text).copied());
    if local.is_some() {
        return local;
    }
    let found = {
        let mut table = shared_table().lock().unwrap_or_else(|e| e.into_inner());
        match table.names.get(text) {
            Some(name) => Some(*name),
            None if table.bytes.saturating_add(text.len()) <= INTERN_MAX_BYTES => {
                let leaked: &'static str = Box::leak(text.to_owned().into_boxed_str());
                table.bytes += text.len();
                table.names.insert(leaked);
                Some(leaked)
            }
            None => None,
        }
    }?;
    LOCAL.with(|set| {
        let mut set = set.borrow_mut();
        if set.len() >= LOCAL_INTERN_MAX {
            set.clear();
        }
        set.insert(found);
    });
    Some(found)
}

impl Name {
    /// The name `text`, interned when the process still has room.
    pub fn new(text: &str) -> Self {
        match intern(text) {
            Some(name) => Name(Repr::Static(name)),
            None => Name(Repr::Shared(Arc::from(text))),
        }
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        match &self.0 {
            Repr::Static(s) => s,
            Repr::Shared(s) => s,
        }
    }
}

impl std::ops::Deref for Name {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for Name {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Borrow<str> for Name {
    #[inline]
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq for Name {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Repr::Static(a), Repr::Static(b)) if std::ptr::eq(*a, *b) => true,
            _ => self.as_str() == other.as_str(),
        }
    }
}

impl Eq for Name {}

impl PartialOrd for Name {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Name {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl std::hash::Hash for Name {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_str().hash(state)
    }
}

impl PartialEq<str> for Name {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for Name {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for Name {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialEq<Name> for str {
    fn eq(&self, other: &Name) -> bool {
        self == other.as_str()
    }
}

impl PartialEq<Name> for &str {
    fn eq(&self, other: &Name) -> bool {
        *self == other.as_str()
    }
}

impl PartialEq<Name> for String {
    fn eq(&self, other: &Name) -> bool {
        self.as_str() == other.as_str()
    }
}

impl serde::Serialize for Name {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl fmt::Debug for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self.as_str(), f)
    }
}

impl From<&str> for Name {
    #[inline]
    fn from(text: &str) -> Self {
        Name::new(text)
    }
}

impl From<&String> for Name {
    #[inline]
    fn from(text: &String) -> Self {
        Name::new(text)
    }
}

impl From<String> for Name {
    #[inline]
    fn from(text: String) -> Self {
        Name::new(&text)
    }
}

impl From<&Name> for Name {
    #[inline]
    fn from(name: &Name) -> Self {
        name.clone()
    }
}

impl From<Arc<str>> for Name {
    #[inline]
    fn from(text: Arc<str>) -> Self {
        Name::new(&text)
    }
}

impl From<&Arc<str>> for Name {
    #[inline]
    fn from(text: &Arc<str>) -> Self {
        Name::new(text)
    }
}

impl From<Name> for String {
    #[inline]
    fn from(name: Name) -> Self {
        name.as_str().to_owned()
    }
}

impl From<&Name> for String {
    #[inline]
    fn from(name: &Name) -> Self {
        name.as_str().to_owned()
    }
}

impl From<Name> for Arc<str> {
    fn from(name: Name) -> Self {
        match name.0 {
            Repr::Static(s) => Arc::from(s),
            Repr::Shared(s) => s,
        }
    }
}

// ──────────────────────────── bindings ────────────────────────────

/// Heap estimate of a row's entries, or unknown: two numbers, the entries
/// as they are and as a copy of them would be (a copied string or list
/// holds exactly its length; the original may hold spare capacity). A copy
/// of the row starts from the second, so it is charged what it owns, as when
/// it was estimated from scratch. Packed as two `u32`s; a row over 4 GiB is
/// never remembered.
///
/// 3.8: the top bit of the second `u32` says the estimate counted a node
/// charged once to its statement's ledger as a reference (see
/// [`Bindings::cached_heap_without_charged_nodes`]), so a row whose copy
/// estimate reaches 2 GiB is never remembered.
struct HeapCell(AtomicU64);

const UNKNOWN: u64 = u64::MAX;

/// A row's remembered entry estimate: (as it is, as a copy would be).
pub(crate) type HeapPair = (usize, usize);

/// The bit of a packed [`HeapCell`] set when the estimate met a node
/// charged once to its ledger.
const CHARGED_NODE: u64 = 1 << 31;

impl HeapCell {
    const fn unknown() -> Self {
        HeapCell(AtomicU64::new(UNKNOWN))
    }
    #[inline]
    fn pack(pair: Option<HeapPair>, charged_node: bool) -> u64 {
        match pair {
            Some((own, copy)) if own < u32::MAX as usize && copy < CHARGED_NODE as usize => {
                ((own as u64) << 32) | copy as u64 | if charged_node { CHARGED_NODE } else { 0 }
            }
            _ => UNKNOWN,
        }
    }
    /// The remembered pair, and whether its estimate met a charged-once node.
    #[inline]
    fn get_marked(&self) -> Option<(HeapPair, bool)> {
        let packed = self.0.load(Ordering::Relaxed);
        (packed != UNKNOWN).then_some((
            (
                (packed >> 32) as usize,
                (packed & (CHARGED_NODE - 1)) as usize,
            ),
            packed & CHARGED_NODE != 0,
        ))
    }
    #[inline]
    fn get(&self) -> Option<HeapPair> {
        self.get_marked().map(|(pair, _)| pair)
    }
    #[inline]
    fn set(&self, pair: Option<HeapPair>, charged_node: bool) {
        self.0
            .store(Self::pack(pair, charged_node), Ordering::Relaxed);
    }
    #[inline]
    fn forget(&mut self) {
        *self.0.get_mut() = UNKNOWN;
    }
}

impl Clone for HeapCell {
    /// A copy owns exact-size copies of the values: it starts from the
    /// second number for both.
    #[inline]
    fn clone(&self) -> Self {
        let marked = self.get_marked();
        HeapCell(AtomicU64::new(Self::pack(
            marked.map(|((_, copy), _)| (copy, copy)),
            marked.is_some_and(|(_, charged_node)| charged_node),
        )))
    }
}

/// A row's bindings: name → value, kept sorted by name.
///
/// Behaves as the `BTreeMap<String, RuntimeValue>` it replaces (3.7):
/// iteration in ascending name order, a later insert of a name replaces the
/// earlier value, `Debug` prints a map. Lookups are a binary search over a
/// handful of entries.
#[derive(Clone, Default)]
pub struct Bindings {
    entries: Vec<(Name, RuntimeValue)>,
    /// The heap estimate of `entries` (names and values, not the tree the
    /// estimate models), once the working-memory accounting computed it;
    /// kept current by `insert`, `remove` and `retain`, forgotten by every
    /// mutable access to a value.
    heap: HeapCell,
}

impl Default for HeapCell {
    fn default() -> Self {
        HeapCell::unknown()
    }
}

impl Bindings {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Bindings {
            entries: Vec::with_capacity(capacity),
            heap: HeapCell::unknown(),
        }
    }

    #[inline]
    fn position(&self, name: &str) -> Result<usize, usize> {
        self.entries
            .binary_search_by(|(key, _)| key.as_str().cmp(name))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn get(&self, name: &str) -> Option<&RuntimeValue> {
        self.position(name).ok().map(|at| &self.entries[at].1)
    }

    pub fn get_key_value(&self, name: &str) -> Option<(&Name, &RuntimeValue)> {
        self.position(name)
            .ok()
            .map(|at| (&self.entries[at].0, &self.entries[at].1))
    }

    /// Mutable access to a value; the remembered heap estimate is dropped.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut RuntimeValue> {
        let at = self.position(name).ok()?;
        self.heap.forget();
        Some(&mut self.entries[at].1)
    }

    #[inline]
    pub fn contains_key(&self, name: &str) -> bool {
        self.position(name).is_ok()
    }

    /// Bind `name` to `value`, returning the value it replaces.
    pub fn insert<K>(&mut self, name: K, value: RuntimeValue) -> Option<RuntimeValue>
    where
        K: AsRef<str> + Into<Name>,
    {
        match self.position(name.as_ref()) {
            Ok(at) => {
                if let Some(heap) = self.heap.get() {
                    let old = super::memory::binding_value_heap(&self.entries[at].1);
                    let new = super::memory::binding_value_heap(&value);
                    // The new value may hold a charged-once node.
                    self.heap.set(Some(sub_add(heap, old, new)), true);
                }
                Some(std::mem::replace(&mut self.entries[at].1, value))
            }
            Err(at) => {
                let name: Name = name.into();
                if let Some(heap) = self.heap.get() {
                    let add = super::memory::binding_entry_heap(&name, &value);
                    // The new value may hold a charged-once node.
                    self.heap.set(Some(sub_add(heap, (0, 0), add)), true);
                }
                note_entry_moves(self.entries.len() - at);
                self.entries.insert(at, (name, value));
                None
            }
        }
    }

    /// Insert many bindings at once: sorted once and merged with the
    /// existing ones in one pass, so `n` new names cost `O(n log n + len)`
    /// instead of one shifting insert each (`O(n * len)`). A name already
    /// bound, or repeated in `batch`, takes the last value given, as
    /// [`Self::insert`] one by one would.
    pub fn insert_batch(&mut self, mut batch: Vec<(Name, RuntimeValue)>) {
        match batch.len() {
            0 => return,
            1 => {
                let (name, value) = batch.pop().expect("one entry");
                self.insert(name, value);
                return;
            }
            _ => {}
        }
        self.heap.forget();
        // Stable: of repeated names the last one given is kept.
        batch.sort_by(|a, b| a.0.cmp(&b.0));
        let mut deduped: Vec<(Name, RuntimeValue)> = Vec::with_capacity(batch.len());
        for entry in batch {
            match deduped.last_mut() {
                Some(last) if last.0 == entry.0 => *last = entry,
                _ => deduped.push(entry),
            }
        }
        let old = std::mem::take(&mut self.entries);
        note_entry_moves(old.len() + deduped.len());
        let mut merged = Vec::with_capacity(old.len() + deduped.len());
        let mut old = old.into_iter().peekable();
        let mut new = deduped.into_iter().peekable();
        loop {
            let take_new = match (old.peek(), new.peek()) {
                (None, None) => break,
                (Some(_), None) => false,
                (None, Some(_)) => true,
                (Some(a), Some(b)) => match a.0.cmp(&b.0) {
                    std::cmp::Ordering::Less => false,
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Equal => {
                        // The new value replaces the bound one.
                        old.next();
                        true
                    }
                },
            };
            let entry = if take_new { new.next() } else { old.next() };
            merged.push(entry.expect("peeked"));
        }
        self.entries = merged;
    }

    pub fn remove(&mut self, name: &str) -> Option<RuntimeValue> {
        self.remove_entry(name).map(|(_, value)| value)
    }

    pub fn remove_entry(&mut self, name: &str) -> Option<(Name, RuntimeValue)> {
        let at = self.position(name).ok()?;
        let (name, value) = self.entries.remove(at);
        if let Some((heap, charged_node)) = self.heap.get_marked() {
            let gone = super::memory::binding_entry_heap(&name, &value);
            self.heap
                .set(Some(sub_add(heap, gone, (0, 0))), charged_node);
        }
        Some((name, value))
    }

    /// Keep the bindings `keep` accepts (it may change values in place, so
    /// the remembered heap estimate is dropped).
    pub fn retain(&mut self, mut keep: impl FnMut(&str, &mut RuntimeValue) -> bool) {
        self.heap.forget();
        self.entries
            .retain_mut(|(name, value)| keep(name.as_str(), value));
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.heap.forget();
    }

    pub fn iter(&self) -> Iter<'_> {
        Iter(self.entries.iter())
    }

    /// Mutable iteration; the remembered heap estimate is dropped.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&Name, &mut RuntimeValue)> {
        self.heap.forget();
        self.entries.iter_mut().map(|(name, value)| (&*name, value))
    }

    pub fn keys(&self) -> Keys<'_> {
        fn key(entry: &(Name, RuntimeValue)) -> &Name {
            &entry.0
        }
        self.entries.iter().map(key)
    }

    pub fn values(&self) -> Values<'_> {
        fn value(entry: &(Name, RuntimeValue)) -> &RuntimeValue {
            &entry.1
        }
        self.entries.iter().map(value)
    }

    /// Mutable values; the remembered heap estimate is dropped.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut RuntimeValue> {
        self.heap.forget();
        self.entries.iter_mut().map(|(_, value)| value)
    }

    pub fn into_keys(self) -> impl Iterator<Item = Name> {
        self.entries.into_iter().map(|(name, _)| name)
    }

    pub fn into_values(self) -> impl Iterator<Item = RuntimeValue> {
        self.entries.into_iter().map(|(_, value)| value)
    }

    pub fn first_key_value(&self) -> Option<(&Name, &RuntimeValue)> {
        self.entries.first().map(|(name, value)| (name, value))
    }

    pub fn last_key_value(&self) -> Option<(&Name, &RuntimeValue)> {
        self.entries.last().map(|(name, value)| (name, value))
    }

    /// The entry for `name`, for in-place insertion.
    pub fn entry<K>(&mut self, name: K) -> Entry<'_, K>
    where
        K: AsRef<str> + Into<Name>,
    {
        match self.position(name.as_ref()) {
            Ok(at) => Entry::Occupied(OccupiedEntry { map: self, at }),
            Err(_) => Entry::Vacant(VacantEntry { map: self, name }),
        }
    }

    /// The bindings as the map they replace (names copied).
    pub fn to_map(&self) -> BTreeMap<String, RuntimeValue> {
        self.iter()
            .map(|(name, value)| (name.as_str().to_owned(), value.clone()))
            .collect()
    }

    /// The bindings as the map they replace (names copied, values moved).
    pub fn into_map(self) -> BTreeMap<String, RuntimeValue> {
        self.entries
            .into_iter()
            .map(|(name, value)| (String::from(name), value))
            .collect()
    }

    /// The remembered heap estimate of the entries (each name's and
    /// value's heap, not the container), if the accounting computed it and
    /// nothing changed a value in place since.
    #[inline]
    pub(crate) fn cached_heap(&self) -> Option<HeapPair> {
        self.heap.get()
    }

    /// The remembered estimate of the entries as they are, when the
    /// estimate met no node charged once to its statement's ledger: the
    /// row's size counted per holder too (3.8).
    #[inline]
    pub(crate) fn cached_heap_without_charged_nodes(&self) -> Option<usize> {
        match self.heap.get_marked() {
            Some(((own, _), false)) => Some(own),
            _ => None,
        }
    }

    /// Remember the heap estimate of the entries (see [`Self::cached_heap`]),
    /// and whether it met a node charged once to its ledger.
    #[inline]
    pub(crate) fn remember_heap(&self, heap: HeapPair, charged_node: bool) {
        self.heap.set(Some(heap), charged_node);
    }

    /// Build from entries already sorted by name with no repeats.
    fn from_sorted(entries: Vec<(Name, RuntimeValue)>) -> Self {
        debug_assert!(entries.windows(2).all(|w| w[0].0 < w[1].0));
        Bindings {
            entries,
            heap: HeapCell::unknown(),
        }
    }
}

// Test counter: binding entries shifted or copied by inserts on this thread
// (an insert in the middle shifts every entry after it).
#[cfg(test)]
thread_local! {
    pub(crate) static ENTRY_MOVES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
fn note_entry_moves(_moved: usize) {
    #[cfg(test)]
    ENTRY_MOVES.with(|moves| moves.set(moves.get() + _moved as u64));
}

#[inline]
fn sub_add(heap: HeapPair, minus: HeapPair, plus: HeapPair) -> HeapPair {
    (
        heap.0.saturating_sub(minus.0).saturating_add(plus.0),
        heap.1.saturating_sub(minus.1).saturating_add(plus.1),
    )
}

impl PartialEq for Bindings {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl fmt::Debug for Bindings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl std::ops::Index<&str> for Bindings {
    type Output = RuntimeValue;
    fn index(&self, name: &str) -> &RuntimeValue {
        self.get(name).expect("no binding with that name")
    }
}

impl<K: Into<Name>> FromIterator<(K, RuntimeValue)> for Bindings {
    /// As `BTreeMap::from_iter`: ascending names, the last value of a
    /// repeated name wins.
    fn from_iter<I: IntoIterator<Item = (K, RuntimeValue)>>(iter: I) -> Self {
        let mut entries: Vec<(Name, RuntimeValue)> = iter
            .into_iter()
            .map(|(name, value)| (name.into(), value))
            .collect();
        if entries.windows(2).all(|w| w[0].0 < w[1].0) {
            return Bindings::from_sorted(entries);
        }
        // Stable: equal names keep their order, and the last one is kept.
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let mut out: Vec<(Name, RuntimeValue)> = Vec::with_capacity(entries.len());
        for entry in entries {
            match out.last_mut() {
                Some(last) if last.0 == entry.0 => *last = entry,
                _ => out.push(entry),
            }
        }
        Bindings::from_sorted(out)
    }
}

impl<K: AsRef<str> + Into<Name>> Extend<(K, RuntimeValue)> for Bindings {
    fn extend<I: IntoIterator<Item = (K, RuntimeValue)>>(&mut self, iter: I) {
        for (name, value) in iter {
            self.insert(name, value);
        }
    }
}

impl From<BTreeMap<String, RuntimeValue>> for Bindings {
    fn from(map: BTreeMap<String, RuntimeValue>) -> Self {
        Bindings::from_sorted(
            map.into_iter()
                .map(|(name, value)| (Name::from(name), value))
                .collect(),
        )
    }
}

impl From<Bindings> for BTreeMap<String, RuntimeValue> {
    fn from(bindings: Bindings) -> Self {
        bindings.into_map()
    }
}

/// [`Bindings::keys`]: names in ascending order.
pub type Keys<'a> =
    std::iter::Map<std::slice::Iter<'a, (Name, RuntimeValue)>, fn(&(Name, RuntimeValue)) -> &Name>;

/// [`Bindings::values`]: values in ascending name order.
pub type Values<'a> = std::iter::Map<
    std::slice::Iter<'a, (Name, RuntimeValue)>,
    fn(&(Name, RuntimeValue)) -> &RuntimeValue,
>;

/// Iterator over `(&Name, &RuntimeValue)` in ascending name order.
#[derive(Clone)]
pub struct Iter<'a>(std::slice::Iter<'a, (Name, RuntimeValue)>);

impl<'a> Iterator for Iter<'a> {
    type Item = (&'a Name, &'a RuntimeValue);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|(name, value)| (name, value))
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl DoubleEndedIterator for Iter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.0.next_back().map(|(name, value)| (name, value))
    }
}

impl ExactSizeIterator for Iter<'_> {}

impl<'a> IntoIterator for &'a Bindings {
    type Item = (&'a Name, &'a RuntimeValue);
    type IntoIter = Iter<'a>;
    fn into_iter(self) -> Iter<'a> {
        self.iter()
    }
}

impl IntoIterator for Bindings {
    type Item = (Name, RuntimeValue);
    type IntoIter = std::vec::IntoIter<(Name, RuntimeValue)>;
    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

/// [`Bindings::entry`].
pub enum Entry<'a, K> {
    Occupied(OccupiedEntry<'a>),
    Vacant(VacantEntry<'a, K>),
}

pub struct OccupiedEntry<'a> {
    map: &'a mut Bindings,
    at: usize,
}

pub struct VacantEntry<'a, K> {
    map: &'a mut Bindings,
    name: K,
}

impl<'a, K: AsRef<str> + Into<Name>> Entry<'a, K> {
    pub fn or_insert_with(self, make: impl FnOnce() -> RuntimeValue) -> &'a mut RuntimeValue {
        match self {
            Entry::Occupied(entry) => {
                entry.map.heap.forget();
                &mut entry.map.entries[entry.at].1
            }
            Entry::Vacant(entry) => {
                let name: Name = entry.name.into();
                let at = entry.map.position(&name).unwrap_err();
                entry.map.heap.forget();
                note_entry_moves(entry.map.entries.len() - at);
                entry.map.entries.insert(at, (name, make()));
                &mut entry.map.entries[at].1
            }
        }
    }

    pub fn or_insert(self, value: RuntimeValue) -> &'a mut RuntimeValue {
        self.or_insert_with(|| value)
    }
}

/// Mapping from binding name → runtime value. Bindings introduced by
/// earlier clauses live until a `WITH` resets the scope or until the
/// outer projection of `RETURN` filters them out.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Row {
    pub bindings: Bindings,
}

impl Row {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with(mut self, name: impl AsRef<str> + Into<Name>, value: RuntimeValue) -> Self {
        self.bindings.insert(name, value);
        self
    }

    #[inline]
    pub fn get(&self, name: &str) -> Option<&RuntimeValue> {
        self.bindings.get(name)
    }

    pub fn set(&mut self, name: impl AsRef<str> + Into<Name>, value: RuntimeValue) {
        self.bindings.insert(name, value);
    }

    pub fn extend<K: AsRef<str> + Into<Name>>(
        &mut self,
        other: impl IntoIterator<Item = (K, RuntimeValue)>,
    ) {
        self.bindings.extend(other);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_with_and_get() {
        let row = Row::new()
            .with("a", RuntimeValue::Integer(1))
            .with("b", RuntimeValue::String("x".into()));
        assert_eq!(row.get("a"), Some(&RuntimeValue::Integer(1)));
        assert_eq!(row.get("missing"), None);
    }

    /// A batch insert ends where inserting one by one ends: sorted names,
    /// the last value of a repeated or already bound name kept.
    #[test]
    fn insert_batch_matches_inserting_one_by_one() {
        let mut rng = Lcg(7);
        for round in 0..200 {
            let mut one_by_one = Bindings::new();
            let mut batched = Bindings::new();
            for _ in 0..(rng.next() % 6) {
                let name = format!("k{}", rng.next() % 20);
                let value = RuntimeValue::Integer(rng.next() as i64);
                one_by_one.insert(name.clone(), value.clone());
                batched.insert(name, value);
            }
            let mut batch = Vec::new();
            for _ in 0..(rng.next() % 12) {
                let name = format!("k{}", rng.next() % 20);
                let value = RuntimeValue::Integer(rng.next() as i64);
                one_by_one.insert(name.clone(), value.clone());
                batch.push((Name::from(name), value));
            }
            batched.insert_batch(batch);
            assert_eq!(batched, one_by_one, "round {round}");
            assert!(batched
                .keys()
                .collect::<Vec<_>>()
                .windows(2)
                .all(|w| w[0] < w[1]));
        }
    }

    /// Small deterministic generator (no extra dependency).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }
    }

    const NAMES: [&str; 12] = [
        "a",
        "b",
        "aa",
        "B",
        "z",
        "_x",
        "n1",
        "n10",
        "n2",
        "",
        "é",
        "  UNNAMED3",
    ];

    /// 3.7: the bindings behave as the `BTreeMap` they replace under random
    /// inserts, overwrites, removals, retains and lookups: same contents,
    /// same iteration order, same `Debug` text, same answers.
    #[test]
    fn bindings_match_btreemap_on_random_operations() {
        for seed in 1..=64u64 {
            let mut rng = Lcg(seed);
            let mut ours = Bindings::new();
            let mut model: BTreeMap<String, RuntimeValue> = BTreeMap::new();
            for step in 0..400 {
                let name = NAMES[(rng.next() % NAMES.len() as u64) as usize];
                let value = RuntimeValue::Integer((rng.next() % 50) as i64);
                match rng.next() % 9 {
                    0..=3 => {
                        assert_eq!(
                            ours.insert(name, value.clone()),
                            model.insert(name.to_string(), value)
                        );
                    }
                    4 => assert_eq!(ours.remove(name), model.remove(name)),
                    5 => {
                        let limit = (rng.next() % 50) as i64;
                        let keep =
                            |v: &RuntimeValue| matches!(v, RuntimeValue::Integer(n) if *n < limit);
                        ours.retain(|_, v| keep(v));
                        model.retain(|_, v| keep(v));
                    }
                    6 => {
                        if let (Some(a), Some(b)) = (ours.get_mut(name), model.get_mut(name)) {
                            *a = RuntimeValue::Integer(step);
                            *b = RuntimeValue::Integer(step);
                        }
                    }
                    7 => {
                        let more: Vec<(String, RuntimeValue)> = (0..3)
                            .map(|_| {
                                (
                                    NAMES[(rng.next() % NAMES.len() as u64) as usize].to_string(),
                                    RuntimeValue::Integer((rng.next() % 50) as i64),
                                )
                            })
                            .collect();
                        ours.extend(more.clone());
                        model.extend(more);
                    }
                    _ => {
                        ours.entry(name)
                            .or_insert_with(|| RuntimeValue::Integer(-1));
                        model
                            .entry(name.to_string())
                            .or_insert_with(|| RuntimeValue::Integer(-1));
                    }
                }
                assert_eq!(ours.len(), model.len());
                assert_eq!(format!("{ours:?}"), format!("{model:?}"));
                let pairs: Vec<(String, RuntimeValue)> = ours
                    .iter()
                    .map(|(k, v)| (k.to_string(), v.clone()))
                    .collect();
                let expected: Vec<(String, RuntimeValue)> =
                    model.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                assert_eq!(pairs, expected);
                for probe in NAMES {
                    assert_eq!(ours.get(probe), model.get(probe));
                    assert_eq!(ours.contains_key(probe), model.contains_key(probe));
                }
                assert_eq!(ours.to_map(), model);
                assert_eq!(Bindings::from(model.clone()), ours);
            }
        }
    }

    /// `FromIterator` keeps the last value of a repeated name, as the map's.
    #[test]
    fn from_iter_matches_btreemap() {
        for seed in 1..=64u64 {
            let mut rng = Lcg(seed);
            let pairs: Vec<(String, RuntimeValue)> = (0..(rng.next() % 20))
                .map(|_| {
                    (
                        NAMES[(rng.next() % NAMES.len() as u64) as usize].to_string(),
                        RuntimeValue::Integer((rng.next() % 50) as i64),
                    )
                })
                .collect();
            let ours: Bindings = pairs.clone().into_iter().collect();
            let model: BTreeMap<String, RuntimeValue> = pairs.into_iter().collect();
            assert_eq!(ours.to_map(), model);
            assert_eq!(format!("{ours:?}"), format!("{model:?}"));
        }
    }

    #[test]
    fn names_compare_as_text() {
        let a = Name::from("person");
        let b = Name::from(String::from("person"));
        assert_eq!(a, b);
        assert_eq!(a, "person");
        assert_eq!(a.as_str(), "person");
        let (a_name, b_name) = (Name::from("a"), Name::from("b"));
        assert!(a_name < b_name);
        assert_eq!(format!("{a:?}"), format!("{:?}", "person"));
        assert_eq!(a.to_string(), "person");
        let shared = Name(Repr::Shared(Arc::from("person")));
        assert_eq!(shared, a);
        assert_eq!(shared.cmp(&a), std::cmp::Ordering::Equal);
    }
}

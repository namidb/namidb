//! Node label sets, interned process-wide.
//!
//! Every node view, node-cache entry and query value carries its label set.
//! Before 3.7 a set was an `Arc<BTreeSet<String>>` shared by the nodes of one
//! decode, so copying a view or building a query value from one incremented
//! and later decremented one counter that every thread reading those labels
//! shared: at 16 connections that cache line moved between cores on every
//! row.
//!
//! A [`LabelSet`] is now a handle to a set kept in an append-only,
//! process-wide table: copying or dropping it touches no shared memory. The
//! table is bounded ([`MAX_INTERNED_SETS`] sets, [`MAX_INTERNED_BYTES`] bytes
//! of names); a set that does not fit once the table is full falls back to a
//! reference-counted set, as before. `NAMIDB_INTERN_LABEL_SETS=0` gives every
//! set the reference-counted form.
//!
//! The handle reads like a `BTreeSet<String>` (it dereferences to one), and
//! equality, ordering, hashing and `Debug` are those of the set, whichever
//! form either side has. Change one with [`LabelSet::make_mut`].
//!
//! Representation: one pointer, the same size as the `Arc` it replaces, so
//! the size of every structure holding one (and every memory estimate built
//! from those sizes) is unchanged. The low bit tells the two forms apart:
//! clear for a set in the table (a `&'static`), set for a set owned by an
//! `Arc` (the pointer `Arc::into_raw` returned).

use std::collections::{BTreeSet, HashSet};
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

/// The most distinct label sets the table keeps.
pub const MAX_INTERNED_SETS: usize = 4096;

/// The most bytes (names plus a per-set and per-name allowance, see
/// [`set_cost`]) the table keeps. The table is never freed: this is the
/// most memory it can hold for the life of the process.
pub const MAX_INTERNED_BYTES: usize = 1 << 20;

/// Environment switch; `0` / `off` / `false` keeps every label set
/// reference-counted, as before 3.7.
pub const INTERN_LABEL_SETS_ENV: &str = "NAMIDB_INTERN_LABEL_SETS";

const SHARED_TAG: usize = 1;

/// A node's label set: a handle to an interned set, or (past the table's
/// bound, or with interning off) a reference-counted one. See the module
/// documentation.
pub struct LabelSet {
    ptr: NonNull<BTreeSet<String>>,
    _owns: PhantomData<Arc<BTreeSet<String>>>,
}

// SAFETY: a `LabelSet` is either a `&'static BTreeSet<String>` or an
// `Arc<BTreeSet<String>>`, both `Send + Sync` because `BTreeSet<String>` is.
unsafe impl Send for LabelSet {}
unsafe impl Sync for LabelSet {}

impl LabelSet {
    #[inline]
    fn is_shared(&self) -> bool {
        self.ptr.as_ptr().addr() & SHARED_TAG != 0
    }

    #[inline]
    fn untagged(&self) -> *mut BTreeSet<String> {
        self.ptr.as_ptr().map_addr(|addr| addr & !SHARED_TAG)
    }

    fn from_static(set: &'static BTreeSet<String>) -> Self {
        let ptr = NonNull::from(set);
        debug_assert_eq!(ptr.as_ptr().addr() & SHARED_TAG, 0);
        LabelSet {
            ptr,
            _owns: PhantomData,
        }
    }

    fn from_arc(set: Arc<BTreeSet<String>>) -> Self {
        let raw = Arc::into_raw(set).cast_mut();
        debug_assert_eq!(raw.addr() & SHARED_TAG, 0);
        let tagged = raw.map_addr(|addr| addr | SHARED_TAG);
        LabelSet {
            // SAFETY: `Arc::into_raw` never returns null, and setting the
            // low bit of a non-null pointer keeps it non-null.
            ptr: unsafe { NonNull::new_unchecked(tagged) },
            _owns: PhantomData,
        }
    }

    /// The interned handle of `set` (see the module documentation).
    pub fn intern(set: BTreeSet<String>) -> Self {
        if !interning_enabled() {
            return LabelSet::from_arc(Arc::new(set));
        }
        if let Some(hit) = recent_hit(&set) {
            return LabelSet::from_static(hit);
        }
        match global_table().intern(set) {
            Ok(interned) => {
                remember_recent(interned);
                LabelSet::from_static(interned)
            }
            Err(set) => LabelSet::from_arc(Arc::new(set)),
        }
    }

    /// A reference-counted set, never interned (the pre-3.7 form).
    pub fn shared(set: BTreeSet<String>) -> Self {
        LabelSet::from_arc(Arc::new(set))
    }

    /// The set, to change in place (like `Arc::make_mut`): an interned or
    /// shared set is copied first, so no other holder sees the change.
    pub fn make_mut(this: &mut Self) -> &mut BTreeSet<String> {
        let mut arc = if this.is_shared() {
            // SAFETY: this handle owns one strong count of the `Arc` whose
            // data pointer it holds; ownership of that count moves to `arc`
            // and `this.ptr` is overwritten below without dropping it.
            unsafe { Arc::from_raw(this.untagged().cast_const()) }
        } else {
            Arc::new((**this).clone())
        };
        Arc::make_mut(&mut arc);
        let raw = Arc::into_raw(arc).cast_mut();
        this.ptr = LabelSet::from_arc_raw_tagged(raw);
        // SAFETY: after `make_mut` the `Arc` is unique (no other strong or
        // weak reference), and `this` holds it, so the borrow of `this`
        // covers every access to the set.
        unsafe { &mut *raw }
    }

    fn from_arc_raw_tagged(raw: *mut BTreeSet<String>) -> NonNull<BTreeSet<String>> {
        debug_assert_eq!(raw.addr() & SHARED_TAG, 0);
        // SAFETY: `raw` came from `Arc::into_raw` (non-null).
        unsafe { NonNull::new_unchecked(raw.map_addr(|addr| addr | SHARED_TAG)) }
    }

    /// Whether `a` and `b` are the same set in memory (not merely equal).
    pub fn ptr_eq(a: &Self, b: &Self) -> bool {
        std::ptr::eq(a.untagged(), b.untagged())
    }

    /// Whether this set lives in the process-wide table.
    pub fn is_interned(&self) -> bool {
        !self.is_shared()
    }
}

impl Drop for LabelSet {
    #[inline]
    fn drop(&mut self) {
        if self.is_shared() {
            // SAFETY: a shared handle owns one strong count of its `Arc`.
            unsafe { Arc::decrement_strong_count(self.untagged().cast_const()) }
        }
    }
}

impl Clone for LabelSet {
    #[inline]
    fn clone(&self) -> Self {
        if self.is_shared() {
            // SAFETY: the `Arc` is alive while `self` holds its count.
            unsafe { Arc::increment_strong_count(self.untagged().cast_const()) }
        }
        LabelSet {
            ptr: self.ptr,
            _owns: PhantomData,
        }
    }
}

impl std::ops::Deref for LabelSet {
    type Target = BTreeSet<String>;

    #[inline]
    fn deref(&self) -> &BTreeSet<String> {
        // SAFETY: the pointer is a `&'static` set or the data of an `Arc`
        // this handle keeps alive.
        unsafe { &*self.untagged() }
    }
}

impl AsRef<BTreeSet<String>> for LabelSet {
    fn as_ref(&self) -> &BTreeSet<String> {
        self
    }
}

impl Default for LabelSet {
    fn default() -> Self {
        LabelSet::intern(BTreeSet::new())
    }
}

impl From<BTreeSet<String>> for LabelSet {
    fn from(set: BTreeSet<String>) -> Self {
        LabelSet::intern(set)
    }
}

impl From<Arc<BTreeSet<String>>> for LabelSet {
    fn from(set: Arc<BTreeSet<String>>) -> Self {
        LabelSet::intern(Arc::unwrap_or_clone(set))
    }
}

impl FromIterator<String> for LabelSet {
    fn from_iter<I: IntoIterator<Item = String>>(iter: I) -> Self {
        LabelSet::intern(iter.into_iter().collect())
    }
}

impl PartialEq for LabelSet {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        LabelSet::ptr_eq(self, other) || **self == **other
    }
}

impl Eq for LabelSet {}

impl PartialOrd for LabelSet {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LabelSet {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (**self).cmp(&**other)
    }
}

impl std::hash::Hash for LabelSet {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (**self).hash(state)
    }
}

impl std::fmt::Debug for LabelSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, f)
    }
}

/// Bytes a set is charged in the table: its names, plus an allowance per
/// name (the string header and B-tree slot) and per set (the set, its box
/// and the table slot).
fn set_cost(set: &BTreeSet<String>) -> usize {
    const PER_SET: usize = 96;
    const PER_NAME: usize = 48;
    set.iter().fold(PER_SET, |sum, name| {
        sum.saturating_add(name.len()).saturating_add(PER_NAME)
    })
}

struct Table {
    sets: HashSet<&'static BTreeSet<String>>,
    bytes: usize,
    max_sets: usize,
    max_bytes: usize,
}

struct Interner {
    table: RwLock<Table>,
    /// Sets that did not fit and were handed out reference-counted.
    overflowed: AtomicU64,
    len: AtomicUsize,
    bytes: AtomicUsize,
}

impl Interner {
    fn new(max_sets: usize, max_bytes: usize) -> Self {
        Interner {
            table: RwLock::new(Table {
                sets: HashSet::new(),
                bytes: 0,
                max_sets,
                max_bytes,
            }),
            overflowed: AtomicU64::new(0),
            len: AtomicUsize::new(0),
            bytes: AtomicUsize::new(0),
        }
    }

    /// The interned copy of `set`, or `set` back when the table is full.
    fn intern(&self, set: BTreeSet<String>) -> Result<&'static BTreeSet<String>, BTreeSet<String>> {
        {
            let table = self
                .table
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&hit) = table.sets.get(&set) {
                return Ok(hit);
            }
            if table.sets.len() >= table.max_sets || table.bytes >= table.max_bytes {
                drop(table);
                self.overflowed.fetch_add(1, Ordering::Relaxed);
                return Err(set);
            }
        }
        let mut table = self
            .table
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&hit) = table.sets.get(&set) {
            return Ok(hit);
        }
        let cost = set_cost(&set);
        if table.sets.len() >= table.max_sets || table.bytes.saturating_add(cost) > table.max_bytes
        {
            drop(table);
            self.overflowed.fetch_add(1, Ordering::Relaxed);
            return Err(set);
        }
        let interned: &'static BTreeSet<String> = Box::leak(Box::new(set));
        table.sets.insert(interned);
        table.bytes = table.bytes.saturating_add(cost);
        self.len.store(table.sets.len(), Ordering::Relaxed);
        self.bytes.store(table.bytes, Ordering::Relaxed);
        Ok(interned)
    }
}

fn global_table() -> &'static Interner {
    static TABLE: OnceLock<Interner> = OnceLock::new();
    TABLE.get_or_init(|| Interner::new(MAX_INTERNED_SETS, MAX_INTERNED_BYTES))
}

fn interning_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(INTERN_LABEL_SETS_ENV))
}

/// Interned sets this thread handed out last: most nodes a thread decodes
/// carry one of a few sets, and a hit here avoids the table's lock.
const RECENT: usize = 8;

thread_local! {
    static RECENT_SETS: std::cell::RefCell<([Option<&'static BTreeSet<String>>; RECENT], usize)> =
        const { std::cell::RefCell::new(([None; RECENT], 0)) };
}

fn recent_hit(set: &BTreeSet<String>) -> Option<&'static BTreeSet<String>> {
    RECENT_SETS.with(|recent| {
        recent
            .borrow()
            .0
            .iter()
            .flatten()
            .find(|candidate| ***candidate == *set)
            .copied()
    })
}

fn remember_recent(set: &'static BTreeSet<String>) {
    RECENT_SETS.with(|recent| {
        let (slots, next) = &mut *recent.borrow_mut();
        slots[*next % RECENT] = Some(set);
        *next = next.wrapping_add(1);
    });
}

/// (distinct sets interned, bytes charged, sets handed out reference-counted
/// because the table was full) for the process.
pub fn interned_label_sets() -> (usize, usize, u64) {
    let table = global_table();
    (
        table.len.load(Ordering::Relaxed),
        table.bytes.load(Ordering::Relaxed),
        table.overflowed.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    fn set(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    fn hash_of<T: Hash + ?Sized>(value: &T) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn equal_sets_intern_to_one_handle_and_read_like_the_set() {
        let a = LabelSet::intern(set(&["Person", "Employee"]));
        let b = LabelSet::from(set(&["Employee", "Person"]));
        assert!(a.is_interned());
        assert!(LabelSet::ptr_eq(&a, &b));
        assert_eq!(a, b);
        assert_eq!(a.len(), 2);
        assert!(a.contains("Person"));
        assert_eq!(
            a.iter().map(String::as_str).collect::<Vec<_>>(),
            ["Employee", "Person"]
        );
        let c = a.clone();
        assert!(LabelSet::ptr_eq(&a, &c));
        drop(a);
        assert!(c.contains("Employee"));
        assert!(LabelSet::default().is_empty());
        assert_eq!(
            std::mem::size_of::<LabelSet>(),
            std::mem::size_of::<Arc<BTreeSet<String>>>()
        );
    }

    #[test]
    fn equality_ordering_hash_and_debug_are_the_sets_in_either_form() {
        let samples = [
            set(&[]),
            set(&["A"]),
            set(&["A", "B"]),
            set(&["B"]),
            set(&["Forum", "Post"]),
            set(&["a"]),
        ];
        for x in &samples {
            for y in &samples {
                for (lx, ly) in [
                    (LabelSet::intern(x.clone()), LabelSet::intern(y.clone())),
                    (LabelSet::shared(x.clone()), LabelSet::intern(y.clone())),
                    (LabelSet::intern(x.clone()), LabelSet::shared(y.clone())),
                    (LabelSet::shared(x.clone()), LabelSet::shared(y.clone())),
                ] {
                    assert_eq!(lx == ly, x == y);
                    assert_eq!(lx.cmp(&ly), x.cmp(y));
                    assert_eq!(lx.partial_cmp(&ly), x.partial_cmp(y));
                    assert_eq!(hash_of(&lx), hash_of(x));
                    assert_eq!(format!("{lx:?}"), format!("{x:?}"));
                    assert_eq!(
                        format!("{lx:?}"),
                        format!("{:?}", Arc::new(x.clone())),
                        "Debug output is the one the Arc gave"
                    );
                }
            }
        }
    }

    #[test]
    fn make_mut_copies_and_never_changes_another_holder() {
        let mut a = LabelSet::intern(set(&["Person"]));
        let b = a.clone();
        assert!(LabelSet::make_mut(&mut a).insert("Admin".to_string()));
        assert_eq!(a, LabelSet::intern(set(&["Admin", "Person"])));
        assert!(!a.is_interned());
        assert_eq!(b, LabelSet::intern(set(&["Person"])));
        // A shared set held twice is copied; held once it is changed in place.
        let c = a.clone();
        assert!(LabelSet::make_mut(&mut a).remove("Person"));
        assert_eq!(*a, set(&["Admin"]));
        assert_eq!(*c, set(&["Admin", "Person"]));
        drop(c);
        let before = a.untagged();
        LabelSet::make_mut(&mut a).insert("X".to_string());
        assert_eq!(
            a.untagged(),
            before,
            "a unique shared set is changed in place"
        );
        assert_eq!(*a, set(&["Admin", "X"]));
    }

    #[test]
    fn past_the_bound_sets_fall_back_to_reference_counted_and_stay_exact() {
        let table = Interner::new(3, 1 << 20);
        let first = table.intern(set(&["L0"])).unwrap();
        assert!(std::ptr::eq(first, table.intern(set(&["L0"])).unwrap()));
        table.intern(set(&["L1"])).unwrap();
        table.intern(set(&["L2"])).unwrap();
        // Full: a new set comes back to the caller; known ones still intern.
        assert_eq!(table.intern(set(&["L3"])).unwrap_err(), set(&["L3"]));
        assert!(std::ptr::eq(first, table.intern(set(&["L0"])).unwrap()));
        assert_eq!(table.overflowed.load(Ordering::Relaxed), 1);
        assert_eq!(table.len.load(Ordering::Relaxed), 3);
        // The byte bound.
        let small = Interner::new(100, set_cost(&set(&["abc"])) + 1);
        small.intern(set(&["abc"])).unwrap();
        assert!(small.intern(set(&["abcd"])).is_err());
        assert_eq!(
            small.bytes.load(Ordering::Relaxed),
            set_cost(&set(&["abc"]))
        );
        // A fallback handle equals and orders like an interned one.
        let shared = LabelSet::shared(set(&["L3"]));
        assert_eq!(shared, LabelSet::intern(set(&["L3"])));
        assert!(!shared.is_interned());
    }

    #[test]
    fn handles_cross_threads() {
        let sets: Vec<LabelSet> = (0..8)
            .map(|i| LabelSet::intern(set(&[&format!("T{}", i % 3)])))
            .collect();
        let shared = LabelSet::shared(set(&["S"]));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..1000 {
                        let copies: Vec<LabelSet> = sets.to_vec();
                        let again = LabelSet::intern(set(&["T1"]));
                        assert!(LabelSet::ptr_eq(&copies[1], &again));
                        drop(shared.clone());
                    }
                });
            }
        });
        assert_eq!(*shared, set(&["S"]));
    }
}

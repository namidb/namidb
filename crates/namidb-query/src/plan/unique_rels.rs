//! Relationship uniqueness of one hop, in space linear in the pattern.
//!
//! Cypher binds every relationship of one MATCH clause (all its
//! comma-separated parts) to a different relationship. Each hop of the plan
//! therefore checks the relationship it is about to bind against the ones
//! the clause bound before it ([`crate::plan::LogicalPlan::Expand`]'s
//! `unique_rels`). Only relationships whose types can coincide are compared
//! (no types means any type).
//!
//! That list used to be a `Vec` of names per hop: hop `k` named the `k`
//! earlier relationships, so a pattern of `n` steps held `n²/2` names, and
//! every copy the optimiser made of the plan copied them again (about 320
//! bytes per pair: a 2,048-step MATCH planned in some 600 MiB).
//!
//! [`UniqueRels`] instead points into one chain per clause: a shared,
//! immutable list of the relationship names the clause bound so far, newest
//! first. A hop holds a pointer to the chain as it was when the hop was
//! planned, the key it compares with (the clause and its own types) and how
//! many links match. Each named relationship adds one link, so the plan
//! grows by a constant per step, and copying a plan copies pointers. The
//! check itself is the same: the relationships the hop must differ from are
//! exactly the ones it listed before, read from the chain when the hop runs.
//!
//! Plans rewritten by hand or by a pass that cannot keep the chain shape
//! use an explicit list ([`UniqueRels::from`] a `Vec`), as before.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Source of clause and chain identities (process-wide, never reused).
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

thread_local! {
    /// Test hook: lower every hop's uniqueness as an explicit list of names
    /// (the pairwise form), so tests can compare the two forms.
    static PAIRWISE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Lower relationship uniqueness on this thread in the pairwise form: one
/// explicit list of names per hop, as before the chain form. For tests that
/// compare the two forms; plans, results and errors must be the same.
#[doc(hidden)]
pub fn set_pairwise_unique_rels_for_tests(on: bool) {
    PAIRWISE.with(|p| p.set(on));
}

fn pairwise() -> bool {
    PAIRWISE.with(|p| p.get())
}

/// What decides whether two hops are compared: the uniqueness scope (one
/// MATCH clause, or one pattern predicate) and the hop's relationship
/// types, sorted and deduplicated (empty = any type).
#[derive(Debug, PartialEq, Eq)]
struct HopKey {
    scope: u64,
    types: Box<[String]>,
}

impl HopKey {
    fn new(scope: u64, types: &[String]) -> Self {
        let mut types = types.to_vec();
        types.sort();
        types.dedup();
        Self {
            scope,
            types: types.into_boxed_slice(),
        }
    }

    /// Two hops of one scope whose types can name the same relationship.
    fn pairs_with(&self, other: &HopKey) -> bool {
        self.scope == other.scope
            && (self.types.is_empty()
                || other.types.is_empty()
                || self.types.iter().any(|t| other.types.contains(t)))
    }
}

/// One relationship a scope bound, and the ones it bound before.
struct Link {
    name: String,
    key: Arc<HopKey>,
    prev: Option<Arc<Link>>,
    /// The chain this link belongs to, and its position from the first link
    /// (0). A chain never branches, so a link is before a hop of the same
    /// chain exactly when its position is lower.
    chain: u64,
    pos: usize,
}

impl Drop for Link {
    /// Unlink iteratively: a long chain would otherwise drop recursively,
    /// one stack frame per link.
    fn drop(&mut self) {
        let mut next = self.prev.take();
        while let Some(link) = next {
            match Arc::try_unwrap(link) {
                Ok(mut owned) => next = owned.prev.take(),
                Err(_) => break,
            }
        }
    }
}

/// A hop with no relationship to compare with, for code that needs a
/// reference.
pub static NO_UNIQUE_RELS: UniqueRels = UniqueRels::new();

/// The relationships a hop must not bind again: see the module docs.
#[derive(Clone, Default)]
pub struct UniqueRels(Repr);

#[derive(Clone, Default)]
enum Repr {
    #[default]
    Empty,
    /// An explicit list, oldest first.
    List(Arc<[String]>),
    /// The links of `tail` and before whose key pairs with `key`; `len`
    /// of them. `chain`/`at`: the chain the hop belongs to and the position
    /// its own link has (or would have) in it.
    Chain {
        tail: Option<Arc<Link>>,
        key: Arc<HopKey>,
        len: usize,
        chain: u64,
        at: usize,
    },
}

/// A chain hop's tail, key, chain id and position.
type ChainParts<'a> = (&'a Option<Arc<Link>>, &'a Arc<HopKey>, u64, usize);

impl UniqueRels {
    /// No relationship to compare with.
    pub const fn new() -> Self {
        Self(Repr::Empty)
    }

    /// How many relationships the hop compares with.
    pub fn len(&self) -> usize {
        match &self.0 {
            Repr::Empty => 0,
            Repr::List(names) => names.len(),
            Repr::Chain { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The names, newest first for a chain, in list order for a list. The
    /// order carries no meaning: the hop differs from all of them.
    pub fn iter(&self) -> Iter<'_> {
        Iter(match &self.0 {
            Repr::Empty => IterRepr::List([].iter()),
            Repr::List(names) => IterRepr::List(names.iter()),
            Repr::Chain { tail, key, len, .. } => IterRepr::Chain {
                link: tail.as_deref(),
                key,
                left: *len,
            },
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.iter().any(|n| n == name)
    }

    /// The names, oldest first (the order the pairwise form listed them).
    pub fn to_vec(&self) -> Vec<String> {
        let mut out: Vec<String> = self.iter().cloned().collect();
        if matches!(self.0, Repr::Chain { .. }) {
            out.reverse();
        }
        out
    }

    /// Only the names `keep` accepts, as an explicit list.
    pub fn filtered(&self, mut keep: impl FnMut(&str) -> bool) -> Self {
        let mut names = self.to_vec();
        names.retain(|n| keep(n));
        Self::from(names)
    }

    fn chain_parts(&self) -> Option<ChainParts<'_>> {
        match &self.0 {
            Repr::Chain {
                tail,
                key,
                chain,
                at,
                ..
            } => Some((tail, key, *chain, *at)),
            _ => None,
        }
    }
}

/// Iterator over [`UniqueRels::iter`].
pub struct Iter<'a>(IterRepr<'a>);

enum IterRepr<'a> {
    List(std::slice::Iter<'a, String>),
    Chain {
        link: Option<&'a Link>,
        key: &'a HopKey,
        left: usize,
    },
}

impl<'a> Iterator for Iter<'a> {
    type Item = &'a String;

    fn next(&mut self) -> Option<&'a String> {
        match &mut self.0 {
            IterRepr::List(it) => it.next(),
            IterRepr::Chain { link, key, left } => {
                while *left > 0 {
                    let current = (*link)?;
                    *link = current.prev.as_deref();
                    if current.key.pairs_with(key) {
                        *left -= 1;
                        return Some(&current.name);
                    }
                }
                None
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.0 {
            IterRepr::List(it) => it.size_hint(),
            IterRepr::Chain { left, .. } => (*left, Some(*left)),
        }
    }
}

impl<'a> IntoIterator for &'a UniqueRels {
    type Item = &'a String;
    type IntoIter = Iter<'a>;

    fn into_iter(self) -> Iter<'a> {
        self.iter()
    }
}

impl From<Vec<String>> for UniqueRels {
    fn from(names: Vec<String>) -> Self {
        if names.is_empty() {
            Self(Repr::Empty)
        } else {
            Self(Repr::List(names.into()))
        }
    }
}

impl FromIterator<String> for UniqueRels {
    fn from_iter<I: IntoIterator<Item = String>>(iter: I) -> Self {
        Self::from(iter.into_iter().collect::<Vec<_>>())
    }
}

impl PartialEq for UniqueRels {
    /// The same names (in the oldest-first order of [`Self::to_vec`]).
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if let (
            Repr::Chain {
                tail: a, key: ka, ..
            },
            Repr::Chain {
                tail: b, key: kb, ..
            },
        ) = (&self.0, &other.0)
        {
            let same_tail = match (a, b) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
            if same_tail && (Arc::ptr_eq(ka, kb) || ka == kb) {
                return true;
            }
        }
        self.to_vec() == other.to_vec()
    }
}

/// Lists of up to this many names print in full; longer ones print their
/// size, so a plan's `Debug` form stays linear in the pattern.
const DEBUG_NAMES: usize = 32;

impl fmt::Debug for UniqueRels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.len() <= DEBUG_NAMES {
            f.debug_list().entries(self.to_vec()).finish()
        } else {
            write!(f, "[{} relationships]", self.len())
        }
    }
}

impl Serialize for UniqueRels {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.to_vec().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for UniqueRels {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<String>::deserialize(deserializer).map(Self::from)
    }
}

// ─────────────────────────── building chains ───────────────────────────

/// How many links of a chain each kind of key pairs with, per scope.
#[derive(Default)]
struct Counts {
    /// Links of any type.
    any: usize,
    /// Links of exactly one type, by type.
    by_type: HashMap<String, usize>,
    /// Links of several types.
    multi: Vec<Arc<HopKey>>,
    total: usize,
}

impl Counts {
    fn add(&mut self, key: &Arc<HopKey>) {
        self.total += 1;
        match key.types.len() {
            0 => self.any += 1,
            1 => *self.by_type.entry(key.types[0].clone()).or_default() += 1,
            _ => self.multi.push(Arc::clone(key)),
        }
    }

    /// The links a hop of `key` (same scope) pairs with.
    fn pairing(&self, key: &HopKey) -> usize {
        if key.types.is_empty() {
            return self.total;
        }
        // `key.types` is deduplicated, so no single-type link counts twice.
        self.any
            + key
                .types
                .iter()
                .map(|t| self.by_type.get(t).copied().unwrap_or(0))
                .sum::<usize>()
            + self.multi.iter().filter(|k| k.pairs_with(key)).count()
    }
}

/// One chain being built, in the order its hops run.
struct ChainBuilder {
    id: u64,
    tail: Option<Arc<Link>>,
    pos: usize,
    counts: HashMap<u64, Counts>,
}

impl ChainBuilder {
    fn new() -> Self {
        Self {
            id: next_id(),
            tail: None,
            pos: 0,
            counts: HashMap::new(),
        }
    }

    /// The uniqueness of a hop of `key` placed next.
    fn hop(&self, key: &Arc<HopKey>) -> UniqueRels {
        let len = self
            .counts
            .get(&key.scope)
            .map(|c| c.pairing(key))
            .unwrap_or(0);
        UniqueRels(Repr::Chain {
            tail: self.tail.clone(),
            key: Arc::clone(key),
            len,
            chain: self.id,
            at: self.pos,
        })
    }

    /// Bind the relationship `name` of `key` next.
    fn push(&mut self, name: String, key: &Arc<HopKey>) {
        self.counts.entry(key.scope).or_default().add(key);
        self.tail = Some(Arc::new(Link {
            name,
            key: Arc::clone(key),
            prev: self.tail.take(),
            chain: self.id,
            pos: self.pos,
        }));
        self.pos += 1;
    }
}

/// The uniqueness scope of one MATCH clause (or one pattern predicate)
/// while it is lowered: the relationships it bound so far.
pub(crate) struct DistinctScope {
    scope: u64,
    chain: ChainBuilder,
    /// The pairwise form ([`set_pairwise_unique_rels_for_tests`]): the
    /// names and types bound so far, oldest first.
    listed: Option<Vec<(String, Vec<String>)>>,
}

impl DistinctScope {
    pub(crate) fn new() -> Self {
        Self {
            scope: next_id(),
            chain: ChainBuilder::new(),
            listed: pairwise().then(Vec::new),
        }
    }

    /// The relationships a hop of `types` must differ from (the ones bound
    /// so far whose types can coincide with its own); then, when the hop
    /// binds a name, add it for the hops after it.
    pub(crate) fn enter(&mut self, types: &[String], name: Option<&str>) -> UniqueRels {
        if let Some(listed) = &mut self.listed {
            let overlap = |a: &[String], b: &[String]| {
                a.is_empty() || b.is_empty() || a.iter().any(|t| b.contains(t))
            };
            let names: Vec<String> = listed
                .iter()
                .filter(|(_, other)| overlap(other, types))
                .map(|(n, _)| n.clone())
                .collect();
            if let Some(name) = name {
                listed.push((name.to_string(), types.to_vec()));
            }
            return UniqueRels::from(names);
        }
        let key = Arc::new(HopKey::new(self.scope, types));
        let rels = self.chain.hop(&key);
        if let Some(name) = name {
            self.chain.push(name.to_string(), &key);
        }
        rels
    }
}

/// For each entry of `types` (relationship types in pattern order, empty =
/// any): whether an entry before it, and one after it, can name the same
/// relationship. Linear in the entries (plus those of several types).
pub(crate) fn overlapping_neighbours(types: &[Vec<String>]) -> Vec<(bool, bool)> {
    let keys: Vec<Arc<HopKey>> = types.iter().map(|t| Arc::new(HopKey::new(0, t))).collect();
    let mut all = Counts::default();
    for k in &keys {
        all.add(k);
    }
    let mut before = Counts::default();
    keys.iter()
        .map(|k| {
            let earlier = before.pairing(k);
            // Every entry pairs with itself.
            let later = all.pairing(k) - earlier - 1;
            before.add(k);
            (earlier > 0, later > 0)
        })
        .collect()
}

// ─────────────────────────── reordering hops ───────────────────────────

/// One hop of a chain a pass replays in a new order.
pub(crate) struct ReorderHop<'a> {
    pub(crate) rel_alias: Option<&'a String>,
    pub(crate) unique_rels: &'a UniqueRels,
}

/// The uniqueness of hops replayed in a new order (`hops`, in the order
/// they now run): each keeps the names of its own list that `keep`
/// accepts (relationships bound before the whole chain), then lists the
/// hops now before it that it was paired with, i.e. one named the other in
/// its list.
///
/// When every hop carries the chain form, and the kept relationships and
/// the pairs are what the chains imply, the result is again in the chain
/// form (linear in the hops); otherwise it is the explicit pairwise
/// computation.
pub(crate) fn reorder(hops: &[ReorderHop<'_>], keep: impl Fn(&str) -> bool) -> Vec<UniqueRels> {
    if let Some(out) = reorder_chains(hops, &keep) {
        return out;
    }
    hops.iter()
        .enumerate()
        .map(|(position, hop)| {
            let mut names: Vec<String> = hop
                .unique_rels
                .to_vec()
                .into_iter()
                .filter(|r| keep(r))
                .collect();
            names.extend(hops[..position].iter().filter_map(|earlier| {
                let name = earlier.rel_alias?;
                let paired = hop.unique_rels.contains(name)
                    || hop
                        .rel_alias
                        .is_some_and(|mine| earlier.unique_rels.contains(mine));
                paired.then(|| name.clone())
            }));
            UniqueRels::from(names)
        })
        .collect()
}

fn reorder_chains(hops: &[ReorderHop<'_>], keep: &dyn Fn(&str) -> bool) -> Option<Vec<UniqueRels>> {
    // Pairwise lowering asked for: keep the explicit form throughout.
    if pairwise() {
        return None;
    }
    struct Hop<'a> {
        name: Option<&'a String>,
        tail: &'a Option<Arc<Link>>,
        key: &'a Arc<HopKey>,
        chain: u64,
        at: usize,
    }
    let parts: Vec<Hop<'_>> = hops
        .iter()
        .map(|h| {
            let (tail, key, chain, at) = h.unique_rels.chain_parts()?;
            Some(Hop {
                name: h.rel_alias,
                tail,
                key,
                chain,
                at,
            })
        })
        .collect::<Option<_>>()?;
    // One chain per scope, or the positions say nothing.
    let mut chain_of: HashMap<u64, u64> = HashMap::new();
    for h in &parts {
        if *chain_of.entry(h.key.scope).or_insert(h.chain) != h.chain {
            return None;
        }
    }
    // Every link the hops' chains hold, once: by (chain, position).
    let mut links: HashMap<(u64, usize), &Link> = HashMap::new();
    for h in &parts {
        let mut link = h.tail.as_deref();
        while let Some(l) = link {
            if links.insert((l.chain, l.pos), l).is_some() {
                break;
            }
            link = l.prev.as_deref();
        }
    }
    // A named hop's own link sits at its position (the hops after it in
    // the original order listed it from there).
    let names: HashSet<&str> = parts
        .iter()
        .filter_map(|h| h.name.map(|n| n.as_str()))
        .collect();
    for h in &parts {
        if let (Some(name), Some(l)) = (h.name, links.get(&(h.chain, h.at))) {
            if l.name != *name {
                return None;
            }
        }
    }
    let own_link = |h: &Hop<'_>| -> bool {
        h.name
            .is_some_and(|n| links.get(&(h.chain, h.at)).is_some_and(|l| l.name == *n))
    };
    // The kept relationships: links of the chains outside the hops that
    // `keep` accepts. Each must be before every hop it pairs with, so it is
    // in that hop's list now, as the chain form will say.
    let mut kept: Vec<&Link> = links
        .values()
        .copied()
        .filter(|l| !names.contains(l.name.as_str()) && keep(&l.name))
        .collect();
    kept.sort_by_key(|l| (l.chain, l.pos));
    let mut kept_names = HashSet::new();
    for l in &kept {
        if !kept_names.insert(l.name.as_str()) {
            return None;
        }
        for h in &parts {
            if l.key.pairs_with(h.key) && !(l.chain == h.chain && l.pos < h.at) {
                return None;
            }
        }
    }
    // A hop's own name that `keep` accepts would stay in the lists it was
    // in whatever the new order; the chain form cannot say that.
    if parts.iter().any(|h| h.name.is_some_and(|n| keep(n))) {
        return None;
    }
    // Two hops pair when one listed the other: same chain, keys that pair,
    // and the earlier one named (and linked). In the new order the chain
    // form lists every named earlier hop whose key pairs; an unnamed hop
    // that ran before a hop it pairs with could not list it, so the forms
    // agree only when no such pair is now reordered.
    for (p, h) in parts.iter().enumerate() {
        for e in &parts[..p] {
            if e.name.is_none() || !e.key.pairs_with(h.key) {
                continue;
            }
            let listed = (e.chain == h.chain && e.at < h.at && own_link(e))
                || (h.name.is_some() && e.chain == h.chain && h.at < e.at && own_link(h));
            if !listed {
                return None;
            }
        }
    }
    let mut builder = ChainBuilder::new();
    for l in kept {
        builder.push(l.name.clone(), &l.key);
    }
    let mut out = Vec::with_capacity(parts.len());
    for h in &parts {
        out.push(builder.hop(h.key));
        if let Some(name) = h.name {
            builder.push(name.clone(), h.key);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(r: &UniqueRels) -> Vec<String> {
        r.to_vec()
    }

    #[test]
    fn a_scope_lists_the_earlier_relationships_whose_types_coincide() {
        let mut scope = DistinctScope::new();
        let k = vec!["K".to_string()];
        let l = vec!["L".to_string()];
        let any: Vec<String> = vec![];
        let kl = vec!["K".to_string(), "L".to_string()];
        assert!(scope.enter(&k, Some("r1")).is_empty());
        assert_eq!(names(&scope.enter(&l, Some("r2"))), Vec::<String>::new());
        assert_eq!(names(&scope.enter(&k, Some("r3"))), vec!["r1"]);
        assert_eq!(
            names(&scope.enter(&any, Some("r4"))),
            vec!["r1", "r2", "r3"]
        );
        assert_eq!(names(&scope.enter(&kl, None)), vec!["r1", "r2", "r3", "r4"]);
        let r = scope.enter(&l, Some("r5"));
        assert_eq!(r.len(), 2);
        assert_eq!(names(&r), vec!["r2", "r4"]);
        assert!(r.contains("r4") && !r.contains("r1"));
    }

    #[test]
    fn the_pairwise_form_lists_the_same_names() {
        let types: Vec<Vec<String>> = vec![
            vec![],
            vec!["A".into()],
            vec!["B".into()],
            vec!["A".into(), "B".into()],
            vec!["B".into(), "B".into()],
            vec!["C".into(), "A".into()],
        ];
        let mut chain = DistinctScope::new();
        set_pairwise_unique_rels_for_tests(true);
        let mut listed = DistinctScope::new();
        set_pairwise_unique_rels_for_tests(false);
        let mut seed = 7u64;
        for i in 0..300 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let t = &types[(seed >> 33) as usize % types.len()];
            let name = format!("r{i}");
            let name = (!(seed >> 20).is_multiple_of(3)).then_some(name.as_str());
            let a = chain.enter(t, name);
            let b = listed.enter(t, name);
            assert_eq!(a, b);
            assert_eq!(a.to_vec(), b.to_vec());
            assert_eq!(a.len(), a.iter().count());
        }
    }

    #[test]
    fn a_long_chain_drops_without_recursion() {
        let mut scope = DistinctScope::new();
        let mut last = UniqueRels::new();
        for i in 0..200_000 {
            last = scope.enter(&[], Some(&format!("r{i}")));
        }
        drop(scope);
        assert_eq!(last.len(), 199_999);
        drop(last);
    }

    #[test]
    fn debug_prints_short_lists_in_full() {
        let r = UniqueRels::from(vec!["a".to_string(), "b".to_string()]);
        assert_eq!(format!("{r:?}"), "[\"a\", \"b\"]");
        let mut scope = DistinctScope::new();
        let mut last = UniqueRels::new();
        for i in 0..40 {
            last = scope.enter(&[], Some(&format!("r{i}")));
        }
        assert_eq!(format!("{last:?}"), "[39 relationships]");
    }

    #[test]
    fn reordering_chains_matches_the_pairwise_computation() {
        // A clause of six hops, some unnamed, mixed types; replay reversed.
        let spec: Vec<(Option<&str>, Vec<String>)> = vec![
            (Some("x"), vec!["K".into()]), // bound before the chain, kept
            (Some("r0"), vec!["K".into()]),
            (Some("r1"), vec![]),
            (Some("r2"), vec!["L".into()]),
            (Some("r3"), vec!["K".into()]),
            (None, vec!["M".into()]),
        ];
        let mut scope = DistinctScope::new();
        let mut rels = Vec::new();
        for (name, types) in &spec {
            rels.push(scope.enter(types, *name));
        }
        let names: Vec<Option<String>> = spec.iter().map(|(n, _)| n.map(String::from)).collect();
        let hops: Vec<ReorderHop<'_>> = (1..spec.len())
            .rev()
            .map(|i| ReorderHop {
                rel_alias: names[i].as_ref(),
                unique_rels: &rels[i],
            })
            .collect();
        let keep = |n: &str| n == "x";
        let fast = reorder_chains(&hops, &keep).expect("chain form");
        let explicit: Vec<UniqueRels> = {
            let lists: Vec<UniqueRels> =
                rels.iter().map(|r| UniqueRels::from(r.to_vec())).collect();
            let hops: Vec<ReorderHop<'_>> = (1..spec.len())
                .rev()
                .map(|i| ReorderHop {
                    rel_alias: names[i].as_ref(),
                    unique_rels: &lists[i],
                })
                .collect();
            reorder(&hops, keep)
        };
        for (a, b) in fast.iter().zip(&explicit) {
            let mut a = a.to_vec();
            let mut b = b.to_vec();
            a.sort();
            b.sort();
            assert_eq!(a, b);
        }
    }
}

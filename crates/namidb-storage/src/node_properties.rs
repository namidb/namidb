//! 3.8: the property map of a node view.
//!
//! A node view's properties were an `Arc<BTreeMap<String, Value>>`: an owned
//! `String` per key and a B-tree leaf with room for eleven entries however
//! few the node has, kept for every node the node-view cache holds. They are
//! now a [`PropMap`] (one vector of entries sorted by key, keys from the
//! process-wide interner of [`namidb_core::prop_map`]) behind the same
//! reference count, trimmed to its length when it is built, so a cached view
//! costs its entries and its values' own heap and little else.
//!
//! [`NodeProperties`] reads like the map (it dereferences to a
//! [`PropMap<Value>`], whose API is the `BTreeMap` subset node code uses);
//! change it in place with [`NodeProperties::make_mut`] (copy-on-write, like
//! `Arc::make_mut`). A query value built from a view copies its keys without
//! interning them again.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::{PropKey, PropMap, Value};

/// A node view's properties: an interned-key [`PropMap`] shared by
/// reference count (a node-cache hit or a copied view points at the same
/// map).
#[derive(Clone, Default, PartialEq)]
pub struct NodeProperties(Arc<PropMap<Value>>);

impl NodeProperties {
    /// Properties from a built map, trimmed to its length (a view lives as
    /// long as the cache keeps it; spare room would be kept with it).
    pub fn new(mut map: PropMap<Value>) -> Self {
        map.shrink_to_fit();
        NodeProperties(Arc::new(map))
    }

    /// The map, to change in place: copied first when another holder shares
    /// it (`Arc::make_mut`).
    pub fn make_mut(&mut self) -> &mut PropMap<Value> {
        Arc::make_mut(&mut self.0)
    }

    /// The map itself when no one else holds it, else these properties back.
    pub fn try_unwrap(self) -> Result<PropMap<Value>, NodeProperties> {
        Arc::try_unwrap(self.0).map_err(NodeProperties)
    }

    /// The map, moved out when no one else holds it, copied otherwise.
    pub fn into_map(self) -> PropMap<Value> {
        Arc::try_unwrap(self.0).unwrap_or_else(|shared| (*shared).clone())
    }

    /// `true` when both point at the same map.
    pub fn ptr_eq(a: &Self, b: &Self) -> bool {
        Arc::ptr_eq(&a.0, &b.0)
    }

    /// How many holders share the map.
    pub fn strong_count(this: &Self) -> usize {
        Arc::strong_count(&this.0)
    }

    /// The entries as a `BTreeMap` (a copy; for code that needs owned keys).
    pub fn to_btree_map(&self) -> BTreeMap<String, Value> {
        self.0.to_btree_map()
    }

    /// Heap bytes these properties hold, counted once for the shared map:
    /// the reference-counted block, the entry vector (by capacity), the
    /// bytes of keys the interner did not take, and the values' own heap
    /// ([`crate::mem_estimate::value_heap_bytes`]).
    pub fn heap_bytes(&self) -> usize {
        let block = 2 * std::mem::size_of::<usize>() + std::mem::size_of::<PropMap<Value>>();
        let entries = self
            .0
            .capacity()
            .saturating_mul(std::mem::size_of::<(PropKey, Value)>());
        self.0.entries().iter().fold(
            crate::mem_estimate::alloc(block).saturating_add(crate::mem_estimate::alloc(entries)),
            |sum, (key, value)| {
                sum.saturating_add(if key.is_interned() {
                    0
                } else {
                    // The name and the box that keeps the key two words.
                    crate::mem_estimate::alloc(key.len())
                        .saturating_add(crate::mem_estimate::alloc(std::mem::size_of::<Box<str>>()))
                })
                .saturating_add(crate::mem_estimate::value_heap_bytes(value))
            },
        )
    }
}

impl std::ops::Deref for NodeProperties {
    type Target = PropMap<Value>;
    #[inline]
    fn deref(&self) -> &PropMap<Value> {
        &self.0
    }
}

impl AsRef<PropMap<Value>> for NodeProperties {
    #[inline]
    fn as_ref(&self) -> &PropMap<Value> {
        &self.0
    }
}

impl namidb_core::prop_map::PropLookup<Value> for NodeProperties {
    #[inline]
    fn lookup(&self, key: &str) -> Option<&Value> {
        self.0.get(key)
    }
}

impl std::fmt::Debug for NodeProperties {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&*self.0, f)
    }
}

impl PartialEq<BTreeMap<String, Value>> for NodeProperties {
    fn eq(&self, other: &BTreeMap<String, Value>) -> bool {
        *self.0 == *other
    }
}

impl PartialEq<PropMap<Value>> for NodeProperties {
    fn eq(&self, other: &PropMap<Value>) -> bool {
        *self.0 == *other
    }
}

impl From<PropMap<Value>> for NodeProperties {
    fn from(map: PropMap<Value>) -> Self {
        NodeProperties::new(map)
    }
}

impl From<BTreeMap<String, Value>> for NodeProperties {
    fn from(map: BTreeMap<String, Value>) -> Self {
        NodeProperties::new(PropMap::from(map))
    }
}

impl From<NodeProperties> for BTreeMap<String, Value> {
    fn from(props: NodeProperties) -> Self {
        props.into_map().into()
    }
}

impl FromIterator<(String, Value)> for NodeProperties {
    fn from_iter<I: IntoIterator<Item = (String, Value)>>(iter: I) -> Self {
        NodeProperties::new(iter.into_iter().collect())
    }
}

impl<'a> IntoIterator for &'a NodeProperties {
    type Item = (&'a str, &'a Value);
    type IntoIter = namidb_core::prop_map::Iter<'a, Value>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> BTreeMap<String, Value> {
        BTreeMap::from([
            ("name".to_string(), Value::Str("Ada".into())),
            ("age".to_string(), Value::I64(36)),
            ("tags".to_string(), Value::List(vec![Value::I64(1)])),
        ])
    }

    #[test]
    fn reads_like_the_btreemap_it_was_built_from() {
        let map = sample();
        let props = NodeProperties::from(map.clone());
        assert_eq!(props, map);
        assert_eq!(props.len(), 3);
        assert_eq!(props.get("age"), Some(&Value::I64(36)));
        assert!(props.get("missing").is_none());
        let keys: Vec<&str> = props.keys().collect();
        assert_eq!(keys, vec!["age", "name", "tags"]);
        assert_eq!(format!("{props:?}"), format!("{map:?}"));
        assert_eq!(BTreeMap::from(props.clone()), map);
        assert_eq!(props.to_btree_map(), map);
        let pairs: Vec<(&str, &Value)> = (&props).into_iter().collect();
        assert_eq!(pairs.len(), 3);
    }

    #[test]
    fn make_mut_copies_a_shared_map_only() {
        let mut a = NodeProperties::from(sample());
        let b = a.clone();
        assert!(NodeProperties::ptr_eq(&a, &b));
        assert_eq!(NodeProperties::strong_count(&a), 2);
        a.make_mut().insert("age".into(), Value::I64(37));
        assert!(!NodeProperties::ptr_eq(&a, &b));
        assert_eq!(b.get("age"), Some(&Value::I64(36)));
        assert_eq!(a.get("age"), Some(&Value::I64(37)));
        // Sole holder: changed in place, no copy.
        let before = &*a as *const PropMap<Value>;
        a.make_mut().remove("tags");
        assert_eq!(&*a as *const PropMap<Value>, before);
        assert!(b.clone().try_unwrap().is_err());
        assert_eq!(b.try_unwrap().map(|m| m.len()).ok(), Some(3));
    }

    #[test]
    fn built_maps_are_trimmed_to_their_length() {
        let mut map = PropMap::with_capacity(64);
        map.insert("a".to_string(), Value::I64(1));
        let props = NodeProperties::new(map);
        assert_eq!(props.capacity(), 1);
        assert!(props.heap_bytes() > 0);
    }
}

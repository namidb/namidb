//! 3.7: the property map of a node value.
//!
//! The map type, its interned keys and the process-wide interner live in
//! [`namidb_core::prop_map`] since 3.8, so storage node views share the
//! layout (and the interned keys) with query values. This module keeps the
//! query-side names.

pub use namidb_core::prop_map::*;

/// The property map of a node value.
pub type NodeProps = PropMap<crate::exec::value::RuntimeValue>;

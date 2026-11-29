//! 3.6 c-plan: `x IN $list` answered from a hash set built once per
//! statement.
//!
//! `x IN $list` compares `x` with every element: `MATCH (a:L) WHERE a.k IN
//! $ids` over a label of N nodes with a list of M values costs N x M
//! comparisons (hundreds of thousands of nodes against ten thousand ids is
//! billions), and an `IN` filter of a vector search pays the same per
//! eligible node. A parameter cannot change while its statement runs, so
//! the first evaluation of `IN $name` over a list of at least
//! [`MIN_SET_LEN`] elements builds a set of its values, kept for the rest
//! of the statement, and every later evaluation probes it.
//!
//! Exactness: the set is built only for a list whose non-null elements are
//! all strings or all integers, and it answers only an item of that same
//! type (where Cypher equality is plain equality). Any other item (a float
//! against integers, a node, a temporal value) compares element by element
//! as before. A miss is `NULL` when the list holds a `NULL` and `false`
//! otherwise, exactly as the element-by-element loop answers.
//!
//! The sets live in the statement's task (installed by
//! [`with_param_sets`]) and answer only for the statement's own parameter
//! map, so a nested evaluation with other parameters never sees them.
//! `NAMIDB_IN_PARAM_SETS=0` turns the route off.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::expr::Params;
use super::value::RuntimeValue;
use crate::exec::plan_limits::{self, Switch};

/// Shorter lists compare element by element.
pub(crate) const MIN_SET_LEN: usize = 32;

enum Keys {
    Strings(HashSet<String>),
    Integers(HashSet<i64>),
}

struct InSet {
    keys: Keys,
    has_null: bool,
}

impl InSet {
    fn build(items: &[RuntimeValue]) -> Option<Self> {
        let has_null = items.iter().any(RuntimeValue::is_null);
        let mut values = items.iter().filter(|v| !v.is_null()).peekable();
        let keys = match values.peek() {
            Some(RuntimeValue::String(_)) | None => Keys::Strings(
                values
                    .map(|v| match v {
                        RuntimeValue::String(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect::<Option<_>>()?,
            ),
            Some(RuntimeValue::Integer(_)) => Keys::Integers(
                values
                    .map(|v| match v {
                        RuntimeValue::Integer(n) => Some(*n),
                        _ => None,
                    })
                    .collect::<Option<_>>()?,
            ),
            Some(_) => return None,
        };
        Some(Self { keys, has_null })
    }

    /// `None` when the item's type is not the set's (compare one by one).
    fn probe(&self, item: &RuntimeValue) -> Option<RuntimeValue> {
        let hit = match (&self.keys, item) {
            (Keys::Strings(keys), RuntimeValue::String(s)) => keys.contains(s.as_str()),
            (Keys::Integers(keys), RuntimeValue::Integer(n)) => keys.contains(n),
            _ => return None,
        };
        Some(if hit {
            RuntimeValue::Bool(true)
        } else if self.has_null {
            RuntimeValue::Null
        } else {
            RuntimeValue::Bool(false)
        })
    }
}

struct ParamSets {
    /// Address of the statement's parameter map.
    root: usize,
    /// Per parameter name: its set, or `None` when the list does not get one.
    sets: RefCell<HashMap<String, Option<Arc<InSet>>>>,
}

tokio::task_local! {
    static PARAM_SETS: ParamSets;
}

static SETS_BUILT: AtomicU64 = AtomicU64::new(0);
static SET_PROBES: AtomicU64 = AtomicU64::new(0);

/// `(sets built, items answered from a set)` since the process started.
pub fn counters() -> (u64, u64) {
    (
        SETS_BUILT.load(Ordering::Relaxed),
        SET_PROBES.load(Ordering::Relaxed),
    )
}

/// Run a statement's future with `params`' `IN` sets in scope.
pub(crate) async fn with_param_sets<F: Future>(params: &Params, fut: F) -> F::Output {
    if !plan_limits::enabled(Switch::InParamSets) {
        return fut.await;
    }
    PARAM_SETS
        .scope(
            ParamSets {
                root: params as *const Params as usize,
                sets: RefCell::new(HashMap::new()),
            },
            fut,
        )
        .await
}

/// `item IN $name` from the statement's set, or `None` to compare one by
/// one (no set in scope, other parameters, a short or mixed list, an item
/// of another type).
pub(crate) fn probe(params: &Params, name: &str, item: &RuntimeValue) -> Option<RuntimeValue> {
    if item.is_null() {
        return None;
    }
    PARAM_SETS
        .try_with(|scope| {
            if scope.root != params as *const Params as usize {
                return None;
            }
            let set = {
                let mut sets = scope.sets.borrow_mut();
                sets.entry(name.to_string())
                    .or_insert_with(|| match params.get(name) {
                        Some(RuntimeValue::List(items)) if items.len() >= MIN_SET_LEN => {
                            let set = InSet::build(items).map(Arc::new);
                            if set.is_some() {
                                SETS_BUILT.fetch_add(1, Ordering::Relaxed);
                            }
                            set
                        }
                        _ => None,
                    })
                    .clone()?
            };
            let answer = set.probe(item)?;
            SET_PROBES.fetch_add(1, Ordering::Relaxed);
            Some(answer)
        })
        .ok()
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(items: Vec<RuntimeValue>) -> Vec<RuntimeValue> {
        items
    }

    #[test]
    fn a_set_answers_like_the_loop() {
        let s = |v: &str| RuntimeValue::String(v.into());
        let strings = InSet::build(&list(vec![s("a"), s("b")])).unwrap();
        assert_eq!(strings.probe(&s("a")), Some(RuntimeValue::Bool(true)));
        assert_eq!(strings.probe(&s("z")), Some(RuntimeValue::Bool(false)));
        assert_eq!(strings.probe(&RuntimeValue::Integer(1)), None);
        let with_null = InSet::build(&list(vec![s("a"), RuntimeValue::Null])).unwrap();
        assert_eq!(with_null.probe(&s("z")), Some(RuntimeValue::Null));
        assert_eq!(with_null.probe(&s("a")), Some(RuntimeValue::Bool(true)));
        let ints = InSet::build(&list(vec![RuntimeValue::Integer(5)])).unwrap();
        assert_eq!(
            ints.probe(&RuntimeValue::Integer(5)),
            Some(RuntimeValue::Bool(true))
        );
        // 5.0 = 5 in Cypher: a float compares one by one.
        assert_eq!(ints.probe(&RuntimeValue::Float(5.0)), None);
        assert!(InSet::build(&list(vec![s("a"), RuntimeValue::Integer(1)])).is_none());
        assert!(InSet::build(&list(vec![RuntimeValue::Float(1.0)])).is_none());
    }
}

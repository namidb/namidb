//! Endpoint filters evaluated on decoded property pages (3.7).
//!
//! A streamed expansion whose next stages are Filters over the endpoint's
//! own properties (`MATCH (a)-[:R]->(m) WHERE $lo <= m.date < $hi`) read
//! every endpoint through the projected route, built a view, a node value
//! and a row for each, and only then dropped most of them. The predicates
//! of those Filters are handed to the projected read instead
//! ([`namidb_storage::read::ProjectedNodeFilter`]): it decodes the pages of
//! the properties they read, evaluates them per row and builds a view only
//! for the rows they pass. The Filters stay in the plan and run again on
//! what passes, so the pushed copy can only remove rows they would remove.
//!
//! What is pushed, so that the answer cannot change:
//! * whole Filter predicates, the leading run of Filters right after the
//!   Expand, each reading the endpoint only as `alias.key` and nothing else
//!   of the row (parameters and literals only), with no subquery, pattern
//!   or non-deterministic function;
//! * evaluated with the executor's own `evaluate`, on a row binding the
//!   endpoint to a node holding exactly the stored values of those keys;
//! * a predicate that raises an error keeps the row (the Filter above
//!   raises it as before).
//!
//! A streamed top-k whose sort keys read only the endpoint's properties
//! also hands its running threshold to the read ([`TopKCut`]): an endpoint
//! that could no longer enter the heap is dropped on the pages too.
//!
//! `NAMIDB_ENDPOINT_PREFILTER=0` turns both off.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use namidb_core::{NodeId, Value};
use namidb_storage::read::ProjectedNodeFilter;

use super::expr::{evaluate, Params};
use super::row::Row;
use super::value::{NodeValue, RuntimeValue};
use crate::parser::{Expression, ExpressionKind};

/// Environment switch; `0` / `off` / `false` turns the pushdown off.
pub const ENDPOINT_PREFILTER_ENV: &str = "NAMIDB_ENDPOINT_PREFILTER";

static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Force the pushdown on or off for the process (`None` = environment).
pub fn set_endpoint_prefilter_for_tests(enabled: Option<bool>) {
    OVERRIDE.store(
        match enabled {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Whether endpoint filters are pushed into projected reads.
pub fn endpoint_prefilter_enabled() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on(ENDPOINT_PREFILTER_ENV))
}

/// Environment switch of the projected route for the levels of a
/// variable-length expansion; `0` reads their endpoints whole, as 3.6 did.
pub const PROJECTED_VAR_LENGTH_ENV: &str = "NAMIDB_PROJECTED_VAR_LENGTH";

static VAR_LENGTH_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Force the variable-length projected route on or off (`None` =
/// environment).
pub fn set_projected_var_length_for_tests(enabled: Option<bool>) {
    VAR_LENGTH_OVERRIDE.store(
        match enabled {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Whether the levels of a variable-length expansion without a path binding
/// read their endpoints through the projected route (3.7).
pub fn projected_var_length_enabled() -> bool {
    match VAR_LENGTH_OVERRIDE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on(PROJECTED_VAR_LENGTH_ENV))
}

fn env_on(name: &str) -> bool {
    !matches!(
        std::env::var(name)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "off" | "false" | "no"
    )
}

/// Functions whose value depends only on their arguments, so evaluating a
/// predicate twice (here and in the Filter) gives the same answer. A call
/// with no argument is never pushed (`rand()`, `timestamp()`, `date()`).
const DETERMINISTIC_FUNCTIONS: &[&str] = &[
    "abs",
    "ceil",
    "coalesce",
    "date",
    "datetime",
    "duration",
    "floor",
    "left",
    "localdatetime",
    "localtime",
    "lower",
    "ltrim",
    "replace",
    "right",
    "round",
    "rtrim",
    "sign",
    "size",
    "sqrt",
    "substring",
    "time",
    "toboolean",
    "tofloat",
    "tointeger",
    "tolower",
    "tostring",
    "toupper",
    "trim",
    "upper",
];

/// Whether `expr` reads nothing of the row but `alias.key` properties, and
/// holds only forms whose evaluation is a pure function of those values and
/// the parameters. Adds the keys to `out`.
fn endpoint_only(expr: &Expression, alias: &str, out: &mut BTreeSet<String>) -> bool {
    let all = |items: &[Expression], out: &mut BTreeSet<String>| {
        items.iter().all(|item| endpoint_only(item, alias, out))
    };
    match &expr.kind {
        ExpressionKind::Literal(_) | ExpressionKind::Parameter(_) => true,
        ExpressionKind::Property(access) => match &access.target.kind {
            ExpressionKind::Variable(id) if id.name == alias => {
                out.insert(access.key.name.clone());
                true
            }
            _ => false,
        },
        ExpressionKind::Index { target, index } => {
            endpoint_only(target, alias, out) && endpoint_only(index, alias, out)
        }
        ExpressionKind::Range { target, from, to } => {
            endpoint_only(target, alias, out)
                && from.as_deref().is_none_or(|e| endpoint_only(e, alias, out))
                && to.as_deref().is_none_or(|e| endpoint_only(e, alias, out))
        }
        ExpressionKind::Unary { expr, .. } | ExpressionKind::IsNull { expr, .. } => {
            endpoint_only(expr, alias, out)
        }
        ExpressionKind::Binary { left, right, .. } => {
            endpoint_only(left, alias, out) && endpoint_only(right, alias, out)
        }
        ExpressionKind::In { item, list } => {
            endpoint_only(item, alias, out) && endpoint_only(list, alias, out)
        }
        ExpressionKind::StringTest {
            target, pattern, ..
        } => endpoint_only(target, alias, out) && endpoint_only(pattern, alias, out),
        ExpressionKind::FunctionCall {
            name,
            args,
            distinct: false,
        } => {
            let lowered = name.joined().to_ascii_lowercase();
            !args.is_empty()
                && DETERMINISTIC_FUNCTIONS.contains(&lowered.as_str())
                && all(args, out)
        }
        ExpressionKind::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            scrutinee
                .as_deref()
                .is_none_or(|e| endpoint_only(e, alias, out))
                && branches.iter().all(|branch| {
                    endpoint_only(&branch.when, alias, out)
                        && endpoint_only(&branch.then, alias, out)
                })
                && otherwise
                    .as_deref()
                    .is_none_or(|e| endpoint_only(e, alias, out))
        }
        ExpressionKind::List(items) => all(items, out),
        _ => false,
    }
}

/// The pushed predicates of one expansion's endpoint.
pub(crate) struct EndpointPrefilter<'a> {
    alias: String,
    predicates: Vec<&'a Expression>,
    properties: Vec<String>,
    params: &'a Params,
    /// A streamed top-k's running threshold over this endpoint.
    cut: Option<&'a TopKCut<'a>>,
    /// A row binding `alias` to a node whose properties are refilled per
    /// candidate, so a candidate costs no allocation of its own.
    scratch: Mutex<Row>,
}

/// The running cut of a streamed top-k whose sort keys read only the
/// endpoint's properties (`ORDER BY m.date DESC, m.id LIMIT 20`): once the
/// heap holds its `skip + limit` rows, a later row whose keys do not sort
/// strictly before the heap's worst cannot enter it (ties lose too: the
/// heap breaks them by arrival, and every row read now arrives after the
/// ones it holds), so the projected read drops it on the decoded pages. The
/// threshold only tightens as the heap fills, so a stale one drops less,
/// never more.
pub(crate) struct TopKCut<'a> {
    alias: String,
    keys: Vec<&'a Expression>,
    descs: Vec<bool>,
    reads: BTreeSet<String>,
    worst: Mutex<Option<Vec<RuntimeValue>>>,
}

impl<'a> TopKCut<'a> {
    /// `None` unless every key reads only `alias.key` values, parameters and
    /// literals (see [`EndpointPrefilter`]).
    pub(crate) fn new(keys: &[(&'a Expression, bool)], alias: &str) -> Option<Self> {
        if !endpoint_prefilter_enabled() || keys.is_empty() {
            return None;
        }
        let mut reads = BTreeSet::new();
        for (key, _) in keys {
            if !endpoint_only(key, alias, &mut reads) {
                return None;
            }
        }
        if reads.is_empty() {
            return None;
        }
        Some(Self {
            alias: alias.to_string(),
            keys: keys.iter().map(|(key, _)| *key).collect(),
            descs: keys.iter().map(|(_, desc)| *desc).collect(),
            reads,
            worst: Mutex::new(None),
        })
    }

    /// The heap is full and `worst` are the key values of its worst row.
    pub(crate) fn tighten(&self, worst: &[RuntimeValue]) {
        if let Ok(mut slot) = self.worst.lock() {
            *slot = Some(worst.to_vec());
        }
    }

    /// Whether a row whose endpoint is bound in `row` could still enter the
    /// heap. An error evaluating a key keeps it.
    fn may_enter(&self, row: &Row, params: &Params) -> bool {
        let Ok(worst) = self.worst.lock() else {
            return true;
        };
        let Some(worst) = worst.as_ref() else {
            return true;
        };
        for ((key, desc), bound) in self.keys.iter().zip(&self.descs).zip(worst) {
            let Ok(value) = evaluate(key, row, params) else {
                return true;
            };
            match super::expr::order_for_sort(&value, bound, *desc) {
                std::cmp::Ordering::Less => return true,
                std::cmp::Ordering::Greater => return false,
                std::cmp::Ordering::Equal => {}
            }
        }
        // Equal keys: the heap keeps the row that arrived first.
        false
    }
}

impl<'a> EndpointPrefilter<'a> {
    /// The leading run of `predicates` (the Filters right after an Expand,
    /// innermost first) that can be pushed for endpoint `alias` of a hop
    /// that keeps `projection`. `None` when nothing can be pushed, the
    /// switch is off, or a pushed key is not in `projection` (the read would
    /// not decode it).
    pub(crate) fn build(
        predicates: &[&'a Expression],
        alias: &str,
        projection: Option<&BTreeSet<String>>,
        params: &'a Params,
    ) -> Option<Self> {
        Self::build_with_cut(predicates, alias, projection, params, None)
    }

    /// [`Self::build`] that also applies `cut`, the running threshold of a
    /// streamed top-k over this endpoint (see [`TopKCut`]).
    pub(crate) fn build_with_cut(
        predicates: &[&'a Expression],
        alias: &str,
        projection: Option<&BTreeSet<String>>,
        params: &'a Params,
        cut: Option<&'a TopKCut<'a>>,
    ) -> Option<Self> {
        if !endpoint_prefilter_enabled() {
            return None;
        }
        let projection = projection?;
        let cut = cut.filter(|cut| {
            cut.alias == alias && cut.reads.iter().all(|key| projection.contains(key))
        });
        let mut pushed = Vec::new();
        let mut keys = BTreeSet::new();
        for predicate in predicates {
            let mut reads = BTreeSet::new();
            if !endpoint_only(predicate, alias, &mut reads)
                || reads.is_empty()
                || !reads.iter().all(|key| projection.contains(key))
            {
                break;
            }
            keys.extend(reads);
            pushed.push(*predicate);
        }
        if let Some(cut) = cut {
            keys.extend(cut.reads.iter().cloned());
        }
        if pushed.is_empty() && cut.is_none() {
            return None;
        }
        let node = NodeValue {
            id: NodeId::from_uuid(uuid::Uuid::nil()),
            labels: Default::default(),
            properties: BTreeMap::new(),
        };
        Some(Self {
            alias: alias.to_string(),
            predicates: pushed,
            properties: keys.into_iter().collect(),
            params,
            cut,
            scratch: Mutex::new(
                Row::new().with(alias.to_string(), RuntimeValue::Node(Arc::new(node))),
            ),
        })
    }

    /// How many predicates are pushed (for tests).
    #[cfg(test)]
    pub(crate) fn pushed(&self) -> usize {
        self.predicates.len()
    }
}

impl ProjectedNodeFilter for EndpointPrefilter<'_> {
    fn properties(&self) -> &[String] {
        &self.properties
    }

    fn accepts(&self, values: &[Option<Value>]) -> bool {
        let Ok(mut row) = self.scratch.lock() else {
            return true;
        };
        {
            let Some(RuntimeValue::Node(node)) = row.bindings.get_mut(&self.alias) else {
                return true;
            };
            let node = Arc::make_mut(node);
            for (key, value) in self.properties.iter().zip(values) {
                match value {
                    Some(value) => {
                        let value = RuntimeValue::from(value.clone());
                        match node.properties.get_mut(key) {
                            Some(slot) => *slot = value,
                            None => {
                                node.properties.insert(key.clone(), value);
                            }
                        }
                    }
                    None => {
                        node.properties.remove(key);
                    }
                }
            }
        }
        for predicate in &self.predicates {
            match evaluate(predicate, &row, self.params) {
                Ok(value) if value.as_bool() == Some(true) => {}
                Ok(_) => return false,
                // The Filter above raises it.
                Err(_) => return true,
            }
        }
        match self.cut {
            Some(cut) => cut.may_enter(&row, self.params),
            None => true,
        }
    }

    fn range_may_pass(&self, slot: usize, min: &Value, max: &Value) -> bool {
        // Only a comparison of the key with a constant, one of the
        // conjuncts of a pushed predicate, can refuse a range: `key < c`
        // fails for every value of `[min, max]` once it fails for `min`.
        // `min` and `max` must be exact (no rounding of the stored values).
        let Some(key) = self.properties.get(slot) else {
            return true;
        };
        // A refused range skips `accepts`, so it may not hide an error the
        // Filter above would raise: only predicates that cannot fail (a
        // conjunction of comparisons and null tests of this node's keys,
        // literals and parameters) may refuse one.
        if !self
            .predicates
            .iter()
            .all(|predicate| self.infallible(predicate))
        {
            return true;
        }
        self.predicates
            .iter()
            .all(|predicate| self.conjunction_may_pass(predicate, key, min, max))
    }
}

impl EndpointPrefilter<'_> {
    /// Whether evaluating `expr` cannot fail on any row: an `AND` of
    /// comparisons (`=`, `<>`, `<`, `<=`, `>`, `>=`) and `IS [NOT] NULL`
    /// tests whose operands are this node's keys, literals or parameters.
    /// Comparisons of any two values answer true, false or null.
    fn infallible(&self, expr: &Expression) -> bool {
        use crate::parser::BinaryOp;
        let operand = |e: &Expression| match &e.kind {
            ExpressionKind::Literal(_) | ExpressionKind::Parameter(_) => true,
            ExpressionKind::Property(access) => matches!(&access.target.kind,
                ExpressionKind::Variable(id) if id.name == self.alias),
            _ => false,
        };
        match &expr.kind {
            ExpressionKind::Binary { op, left, right } => match op {
                BinaryOp::And => self.infallible(left) && self.infallible(right),
                BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge => operand(left) && operand(right),
                _ => false,
            },
            ExpressionKind::IsNull { expr, .. } => operand(expr),
            _ => false,
        }
    }
}

impl EndpointPrefilter<'_> {
    /// `false` only when `expr` is a conjunction holding a comparison of
    /// `alias.key` with a constant that evaluates to `false` at the end of
    /// `[min, max]` where it is most likely to hold.
    fn conjunction_may_pass(&self, expr: &Expression, key: &str, min: &Value, max: &Value) -> bool {
        use crate::parser::BinaryOp;
        let ExpressionKind::Binary { op, left, right } = &expr.kind else {
            return true;
        };
        if *op == BinaryOp::And {
            return self.conjunction_may_pass(left, key, min, max)
                && self.conjunction_may_pass(right, key, min, max);
        }
        let is_key = |e: &Expression| {
            matches!(&e.kind, ExpressionKind::Property(access)
                if access.key.name == key
                    && matches!(&access.target.kind,
                        ExpressionKind::Variable(id) if id.name == self.alias))
        };
        let is_constant = |e: &Expression| {
            matches!(
                &e.kind,
                ExpressionKind::Literal(_) | ExpressionKind::Parameter(_)
            )
        };
        let smallest = match (
            is_key(left) && is_constant(right),
            is_key(right) && is_constant(left),
        ) {
            // `key < c`, `key <= c`, `c > key`, `c >= key`: try `min`.
            (true, false) => match op {
                BinaryOp::Lt | BinaryOp::Le => true,
                BinaryOp::Gt | BinaryOp::Ge => false,
                _ => return true,
            },
            (false, true) => match op {
                BinaryOp::Gt | BinaryOp::Ge => true,
                BinaryOp::Lt | BinaryOp::Le => false,
                _ => return true,
            },
            _ => return true,
        };
        let probe = if smallest { min } else { max };
        let mut row = Row::new();
        let node = NodeValue {
            id: NodeId::from_uuid(uuid::Uuid::nil()),
            labels: Default::default(),
            properties: BTreeMap::from([(key.to_string(), RuntimeValue::from(probe.clone()))]),
        };
        row.set(self.alias.clone(), RuntimeValue::Node(Arc::new(node)));
        !matches!(
            evaluate(expr, &row, self.params),
            Ok(RuntimeValue::Bool(false))
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;

    fn where_of(text: &str) -> Expression {
        let query = parse(&format!("RETURN {text} AS r")).expect("parse");
        match &query.head.clauses[0] {
            crate::parser::Clause::Return(r) => r.items[0].expression.clone(),
            _ => panic!("a RETURN"),
        }
    }

    fn params() -> Params {
        let mut params = Params::new();
        params.insert("lo".into(), RuntimeValue::Integer(10));
        params.insert("hi".into(), RuntimeValue::Integer(20));
        params
    }

    fn keep(keys: &[&str]) -> BTreeSet<String> {
        keys.iter().map(|k| k.to_string()).collect()
    }

    #[test]
    fn only_endpoint_properties_and_constants_are_pushed() {
        let params = params();
        let ok = where_of("$hi > m.date >= $lo");
        let filter =
            EndpointPrefilter::build(&[&ok], "m", Some(&keep(&["date"])), &params).expect("pushed");
        assert_eq!(filter.properties(), &["date".to_string()]);
        assert!(filter.accepts(&[Some(Value::I64(10))]));
        assert!(!filter.accepts(&[Some(Value::I64(20))]));
        assert!(!filter.accepts(&[None]), "a missing date is null: refused");
        assert!(!filter.accepts(&[Some(Value::Null)]));
        assert!(filter.range_may_pass(0, &Value::I64(0), &Value::I64(10)));
        assert!(!filter.range_may_pass(0, &Value::I64(0), &Value::I64(9)));
        assert!(!filter.range_may_pass(0, &Value::I64(20), &Value::I64(30)));
        assert!(filter.range_may_pass(0, &Value::I64(19), &Value::I64(30)));
        // A predicate that can fail on a row (an integer division by zero)
        // never refuses a range: the Filter above must still raise it.
        let fallible = where_of("m.date < $lo AND m.date / 0 > 1");
        let filter = EndpointPrefilter::build(&[&fallible], "m", Some(&keep(&["date"])), &params)
            .expect("pushed");
        assert!(filter.range_may_pass(0, &Value::I64(20), &Value::I64(30)));
        let infallible = where_of("m.date < $lo AND m.date IS NOT NULL AND m.date <> 3");
        let filter = EndpointPrefilter::build(&[&infallible], "m", Some(&keep(&["date"])), &params)
            .expect("pushed");
        assert!(!filter.range_may_pass(0, &Value::I64(20), &Value::I64(30)));

        // Not in the projection: nothing to evaluate on.
        assert!(EndpointPrefilter::build(&[&ok], "m", Some(&keep(&["x"])), &params).is_none());
        assert!(EndpointPrefilter::build(&[&ok], "m", None, &params).is_none());
        // Reads another binding, the node itself, or a random value.
        for text in ["m.date > n.date", "m = n", "id(m) > 3", "m.date > rand()"] {
            let expr = where_of(text);
            assert!(
                EndpointPrefilter::build(&[&expr], "m", Some(&keep(&["date"])), &params).is_none(),
                "{text} must not be pushed"
            );
        }
        // Only the leading run: a later pushable Filter after one that is
        // not stays where it is.
        let other = where_of("m.date > n.date");
        let filter =
            EndpointPrefilter::build(&[&ok, &other, &ok], "m", Some(&keep(&["date"])), &params)
                .expect("the first one");
        assert_eq!(filter.pushed(), 1);
        assert!(
            EndpointPrefilter::build(&[&other, &ok], "m", Some(&keep(&["date"])), &params)
                .is_none()
        );
    }

    #[test]
    fn an_error_keeps_the_row() {
        let params = params();
        let expr = where_of("m.n / 0 > 1");
        let filter =
            EndpointPrefilter::build(&[&expr], "m", Some(&keep(&["n"])), &params).expect("pushed");
        assert!(filter.accepts(&[Some(Value::I64(1))]));
    }
}

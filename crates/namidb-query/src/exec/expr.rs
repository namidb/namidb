//! Cypher expression evaluator.
//!
//! Implements three-valued logic per RFC-008 §"Semántica NULL".

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use regex::Regex;

use super::row::Row;
use super::value::RuntimeValue;
use crate::parser::{BinaryOp, Expression, ExpressionKind, Literal, SourceSpan, StringOp, UnaryOp};

/// Classification of an [`EvalError`]. `Unsupported` distinguishes a feature
/// the engine deliberately does not implement (e.g. an unknown function) from
/// a genuine internal bug, so transports can surface a typed "not supported"
/// error instead of a bare 500.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalErrorKind {
    /// Anything not specifically classified — treated as an internal error.
    Generic,
    /// A feature the engine does not support (unknown function, unsupported
    /// expression form). Maps to a "not supported" error on every transport.
    Unsupported,
    /// The query deadline fired inside expression evaluation (a long
    /// `range()` build). Converted to [`ExecError::Timeout`] so the
    /// taxonomy matches every other timeout site.
    Timeout,
    /// The operator cancel flag fired inside expression evaluation.
    /// Converted to [`ExecError::Cancelled`].
    Cancelled,
    /// A list built inside expression evaluation (`range()`) would exceed
    /// the query's working-memory budget. Converted to
    /// [`ExecError::MemoryLimit`].
    MemoryLimit(crate::exec::memory::QueryMemoryExceeded),
}

impl EvalError {
    pub(crate) fn interrupted(kind: EvalErrorKind, span: SourceSpan) -> Self {
        Self {
            message: "expression evaluation interrupted".into(),
            span,
            kind,
        }
    }
}

/// Runtime error returned by expression / executor code. Carries a span
/// for diagnostics and a [`EvalErrorKind`] for typed classification.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalError {
    pub message: String,
    pub span: SourceSpan,
    pub kind: EvalErrorKind,
}

impl EvalError {
    pub fn new(msg: impl Into<String>, span: SourceSpan) -> Self {
        Self {
            message: msg.into(),
            span,
            kind: EvalErrorKind::Generic,
        }
    }

    /// Construct an `Unsupported` error (unknown function, unimplemented form).
    pub fn unsupported(msg: impl Into<String>, span: SourceSpan) -> Self {
        Self {
            message: msg.into(),
            span,
            kind: EvalErrorKind::Unsupported,
        }
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EvalError: {} at {}", self.message, self.span)
    }
}

impl std::error::Error for EvalError {}

/// Parameters bound at execution time (e.g. `$personId`).
pub type Params = BTreeMap<String, RuntimeValue>;

/// Evaluate `expr` against the current `row` and `params`. Returns
/// `RuntimeValue::Null` for any operation where a NULL propagates per
/// three-valued logic.
pub fn evaluate(expr: &Expression, row: &Row, params: &Params) -> Result<RuntimeValue, EvalError> {
    let span = expr.span;
    match &expr.kind {
        ExpressionKind::Literal(l) => Ok(literal_to_runtime(l)),
        ExpressionKind::Reduce(r) => eval_reduce(r, row, params),
        ExpressionKind::Star => Err(EvalError::new("`*` is only valid inside `count(*)`", span)),
        ExpressionKind::Variable(id) => row
            .get(&id.name)
            .cloned()
            .ok_or_else(|| EvalError::new(format!("binding `{}` not bound", id.name), id.span)),
        ExpressionKind::Parameter(name) => params
            .get(name)
            .cloned()
            .ok_or_else(|| EvalError::new(format!("parameter `${}` not provided", name), span)),
        // Operands are read through `evaluate_ref` (3.6): `a.text`, `xs[i]`,
        // `x IN xs`, `size(xs)`, `id(n)` borrow the bound value instead of
        // deep-copying the node or list first.
        ExpressionKind::Property(p) => match evaluate_ref(&p.target, row, params)? {
            Cow::Borrowed(target) => Ok(property_access(target, &p.key.name)),
            Cow::Owned(target) => Ok(property_take(target, &p.key.name)),
        },
        ExpressionKind::Index { target, index } => {
            let t = evaluate_ref(target, row, params)?;
            let i = evaluate_ref(index, row, params)?;
            Ok(index_into(&t, &i))
        }
        ExpressionKind::Range { target, from, to } => {
            let t = evaluate_ref(target, row, params)?;
            let from_v = match from {
                Some(e) => Some(evaluate_ref(e, row, params)?),
                None => None,
            };
            let to_v = match to {
                Some(e) => Some(evaluate_ref(e, row, params)?),
                None => None,
            };
            Ok(range_into(&t, from_v.as_deref(), to_v.as_deref()))
        }
        ExpressionKind::Unary { op, expr: inner } => {
            let v = evaluate_ref(inner, row, params)?;
            eval_unary(*op, &v, span)
        }
        ExpressionKind::Binary { op, left, right } => {
            let l = evaluate_ref(left, row, params)?;
            let r = evaluate_ref(right, row, params)?;
            eval_binary(*op, &l, &r, span)
        }
        ExpressionKind::In { item, list } => {
            let item_v = evaluate_ref(item, row, params)?;
            // 3.6 c-plan: a long `IN $list` probes a set built once per
            // statement (see `exec::in_sets`).
            if let ExpressionKind::Parameter(name) = &list.kind {
                if let Some(answer) = crate::exec::in_sets::probe(params, name, &item_v) {
                    return Ok(answer);
                }
            }
            if let ExpressionKind::List(items) = &list.kind {
                if let Some(answer) = eval_in_literals(&item_v, items) {
                    return Ok(answer);
                }
            }
            let list_v = evaluate_ref(list, row, params)?;
            Ok(eval_in(&item_v, &list_v))
        }
        ExpressionKind::StringTest {
            op,
            target,
            pattern,
        } => {
            let t = evaluate_ref(target, row, params)?;
            let p = evaluate_ref(pattern, row, params)?;
            Ok(eval_string_test(*op, &t, &p))
        }
        ExpressionKind::IsNull {
            expr: inner,
            negated,
        } => {
            let v = evaluate_ref(inner, row, params)?;
            let is_null = v.is_null();
            Ok(RuntimeValue::Bool(if *negated {
                !is_null
            } else {
                is_null
            }))
        }
        ExpressionKind::FunctionCall {
            name,
            args,
            distinct: _,
        } => {
            // The lowercased name, without a heap allocation for the usual
            // one-segment name (this ran on every row of every function call).
            let mut lowered = LowercaseName::default();
            let name_str = lowered.of(name);
            // 3.8: the tolerant pushed copy of a filter on a computed alias
            // (`optimize::pushdown`, `NAMIDB_PUSHDOWN_COMPUTED`). It drops a
            // row only when its predicate is `false` or `null`; a row whose
            // predicate raises (or yields another kind) is kept, so the
            // original filter above decides it and raises as before.
            if name_str == KEEP_ON_ERROR {
                if let [predicate] = args.as_slice() {
                    return Ok(match evaluate(predicate, row, params) {
                        Ok(value @ (RuntimeValue::Bool(false) | RuntimeValue::Null)) => value,
                        Ok(_) | Err(_) => RuntimeValue::Bool(true),
                    });
                }
            }
            // Borrowed arguments: a function copies only what it returns.
            if let [single] = args.as_slice() {
                let arg = evaluate_ref(single, row, params)?;
                return call_scalar_function(name_str, &[arg.as_ref()], span);
            }
            let evaluated: Vec<Cow<'_, RuntimeValue>> = args
                .iter()
                .map(|a| evaluate_ref(a, row, params))
                .collect::<Result<_, _>>()?;
            let refs: Vec<&RuntimeValue> = evaluated.iter().map(Cow::as_ref).collect();
            call_scalar_function(name_str, &refs, span)
        }
        ExpressionKind::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            let scrut_v = match scrutinee {
                Some(s) => Some(evaluate_ref(s, row, params)?),
                None => None,
            };
            for b in branches {
                let when_v = evaluate_ref(&b.when, row, params)?;
                let matched = if let Some(s) = &scrut_v {
                    is_equal(s, &when_v)
                } else {
                    when_v.as_bool().unwrap_or(false)
                };
                if matched {
                    return evaluate(&b.then, row, params);
                }
            }
            match otherwise {
                Some(e) => evaluate(e, row, params),
                None => Ok(RuntimeValue::Null),
            }
        }
        ExpressionKind::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(evaluate(it, row, params)?);
            }
            check_value_nesting(out.iter(), span)?;
            Ok(RuntimeValue::List(out))
        }
        ExpressionKind::Map(m) => {
            let mut out = BTreeMap::new();
            for (k, v) in &m.entries {
                out.insert(k.name.clone(), evaluate(v, row, params)?);
            }
            check_value_nesting(out.values(), span)?;
            Ok(RuntimeValue::Map(out))
        }
        ExpressionKind::ListComprehension(lc) => eval_list_comprehension(lc, row, params),
        ExpressionKind::Quantifier(q) => eval_quantifier(q, row, params),
        // The planner turns these into operators where it supports them
        // (a pattern comprehension as a top-level projection item, EXISTS as
        // a predicate). One that reaches evaluation sits somewhere that is
        // not supported yet: say so as a client-facing `unsupported`, like
        // the planner's own rejection, not as an evaluation error with
        // internal wording.
        // 3.8: lowering hoists them out of RETURN, WITH, WHERE, ORDER BY,
        // UNWIND, SET, CREATE / MERGE property maps and MERGE actions,
        // inline MATCH property maps, FOREACH lists and procedure
        // arguments, also inside CASE, function calls and list
        // comprehensions. What is left is a reduce() body, the clauses
        // inside a FOREACH body and DELETE targets.
        ExpressionKind::PatternComprehension(_) => Err(EvalError::unsupported(
            "a pattern comprehension is not supported inside a reduce() body, a \
             FOREACH body or a DELETE target; compute the list in a WITH first",
            span,
        )),
        ExpressionKind::Exists(_) | ExpressionKind::ExistsSubquery(_) => {
            Err(EvalError::unsupported(
                "EXISTS is not supported inside a reduce() body, a FOREACH body or a \
                 DELETE target; compute it in a WITH first",
                span,
            ))
        }
        // Lowering hoists COUNT/COLLECT subqueries out of the positions it
        // supports; one that reaches evaluation sits elsewhere.
        ExpressionKind::Subquery(_) => Err(EvalError::unsupported(
            "COUNT { … } / COLLECT { … } is not supported inside a reduce() body, \
             a FOREACH body or a DELETE target; compute it in a WITH first",
            span,
        )),
    }
}

/// [`evaluate`] that borrows when the value already exists: a bound variable,
/// a parameter, a property of a bound node / relationship / map, or an
/// element of a bound list or map. Anything computed comes back owned. The
/// result is identical to `evaluate`'s; only the copy is skipped.
/// Name of the tolerant pre-filter wrapper (3.8, see `optimize::pushdown`):
/// `__keep_on_error(p)` is `p` when `p` evaluates to `false` or `null`, and
/// `true` otherwise, an evaluation error included.
pub const KEEP_ON_ERROR: &str = "__keep_on_error";

pub fn evaluate_ref<'r>(
    expr: &Expression,
    row: &'r Row,
    params: &'r Params,
) -> Result<Cow<'r, RuntimeValue>, EvalError> {
    match &expr.kind {
        ExpressionKind::Variable(id) => row
            .get(&id.name)
            .map(Cow::Borrowed)
            .ok_or_else(|| EvalError::new(format!("binding `{}` not bound", id.name), id.span)),
        ExpressionKind::Parameter(name) => params.get(name).map(Cow::Borrowed).ok_or_else(|| {
            EvalError::new(format!("parameter `${}` not provided", name), expr.span)
        }),
        ExpressionKind::Property(p) => Ok(match evaluate_ref(&p.target, row, params)? {
            Cow::Borrowed(target) => match property_ref(target, &p.key.name) {
                Some(value) => Cow::Borrowed(value),
                None => Cow::Owned(property_access(target, &p.key.name)),
            },
            Cow::Owned(target) => Cow::Owned(property_take(target, &p.key.name)),
        }),
        ExpressionKind::Index { target, index } => {
            let t = evaluate_ref(target, row, params)?;
            let i = evaluate_ref(index, row, params)?;
            Ok(match t {
                Cow::Borrowed(t) => match index_ref(t, &i) {
                    Some(value) => Cow::Borrowed(value),
                    None => Cow::Owned(index_into(t, &i)),
                },
                Cow::Owned(t) => Cow::Owned(index_into(&t, &i)),
            })
        }
        _ => evaluate(expr, row, params).map(Cow::Owned),
    }
}

/// The stored property `key` of `target`, when it exists as a value
/// (`_id` and missing keys are computed by [`property_access`]).
fn property_ref<'v>(target: &'v RuntimeValue, key: &str) -> Option<&'v RuntimeValue> {
    match target {
        RuntimeValue::Node(n) if key != "_id" => n.properties.get(key),
        RuntimeValue::Rel(r) if key != "_id" => r.properties.get(key),
        RuntimeValue::Map(m) => m.get(key),
        _ => None,
    }
}

/// [`property_access`] on an owned target: moves the property out.
pub(crate) fn property_take(target: RuntimeValue, key: &str) -> RuntimeValue {
    match target {
        RuntimeValue::Node(n) if key != "_id" => match Arc::try_unwrap(n) {
            Ok(mut n) => n.properties.remove(key).unwrap_or(RuntimeValue::Null),
            Err(n) => n.properties.get(key).cloned().unwrap_or(RuntimeValue::Null),
        },
        RuntimeValue::Rel(mut r) if key != "_id" => {
            r.properties.remove(key).unwrap_or(RuntimeValue::Null)
        }
        RuntimeValue::Map(mut m) => m.remove(key).unwrap_or(RuntimeValue::Null),
        other => property_access(&other, key),
    }
}

/// The element [`index_into`] would return, borrowed, when it exists.
fn index_ref<'v>(target: &'v RuntimeValue, index: &RuntimeValue) -> Option<&'v RuntimeValue> {
    match (target, index) {
        (RuntimeValue::List(items), RuntimeValue::Integer(i)) => {
            let len = items.len() as i64;
            let resolved = if *i < 0 { len + i } else { *i };
            if resolved < 0 || resolved >= len {
                None
            } else {
                items.get(resolved as usize)
            }
        }
        (RuntimeValue::Map(m), RuntimeValue::String(k)) => m.get(k),
        _ => None,
    }
}

/// `__map_project(target, include_all, {entries})`: the properties of
/// `target` when `include_all`, overlaid with `entries` in order. A null
/// target projects to null (Neo4j semantics).
fn eval_map_projection(
    args: &[&RuntimeValue],
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    let [target, include_all, RuntimeValue::Map(entries)] = args else {
        return Err(EvalError::new("malformed map projection", span));
    };
    let include = matches!(include_all, RuntimeValue::Bool(true));
    let mut out: BTreeMap<String, RuntimeValue> = match target {
        RuntimeValue::Null => return Ok(RuntimeValue::Null),
        RuntimeValue::Node(n) if include => n.properties.to_btree_map(),
        RuntimeValue::Rel(r) if include => r.properties.clone(),
        RuntimeValue::Map(m) if include => m.clone(),
        RuntimeValue::Node(_) | RuntimeValue::Rel(_) | RuntimeValue::Map(_) => Default::default(),
        _ => {
            return Err(EvalError::new(
                "a map projection needs a node, relationship or map",
                span,
            ))
        }
    };
    for (key, value) in entries {
        out.insert(key.clone(), value.clone());
    }
    Ok(RuntimeValue::Map(out))
}

fn literal_to_runtime(l: &Literal) -> RuntimeValue {
    match l {
        Literal::Integer(n) => RuntimeValue::Integer(*n),
        Literal::Float(f) => RuntimeValue::Float(*f),
        Literal::String(s) => RuntimeValue::String(s.clone()),
        Literal::Boolean(b) => RuntimeValue::Bool(*b),
        Literal::Null => RuntimeValue::Null,
    }
}

fn property_access(target: &RuntimeValue, key: &str) -> RuntimeValue {
    match target {
        RuntimeValue::Null => RuntimeValue::Null,
        RuntimeValue::Node(n) => match key {
            // `_id` materialises the internal NodeId. Plain `id` falls
            // through to the property map so users can store their own.
            "_id" => RuntimeValue::String(n.id.to_string()),
            _ => n.properties.get(key).cloned().unwrap_or(RuntimeValue::Null),
        },
        RuntimeValue::Rel(r) => match key {
            // Rel internal identifier — see Node accessor above for the
            // rationale behind the `_id` sigil.
            "_id" => RuntimeValue::String(r.legacy_id()),
            _ => r.properties.get(key).cloned().unwrap_or(RuntimeValue::Null),
        },
        RuntimeValue::Map(m) => m.get(key).cloned().unwrap_or(RuntimeValue::Null),
        other => super::temporal::property(other, key)
            .or_else(|| super::spatial::property(other, key))
            .unwrap_or(RuntimeValue::Null),
    }
}

fn index_into(target: &RuntimeValue, index: &RuntimeValue) -> RuntimeValue {
    match (target, index) {
        (RuntimeValue::Null, _) | (_, RuntimeValue::Null) => RuntimeValue::Null,
        (RuntimeValue::List(items), RuntimeValue::Integer(i)) => {
            let len = items.len() as i64;
            let resolved = if *i < 0 { len + i } else { *i };
            if resolved < 0 || resolved >= len {
                RuntimeValue::Null
            } else {
                items[resolved as usize].clone()
            }
        }
        (RuntimeValue::Map(m), RuntimeValue::String(k)) => {
            m.get(k).cloned().unwrap_or(RuntimeValue::Null)
        }
        // A typed vector (a packed `$f32_b64` parameter, an indexed vector
        // property) subscripts like the float list it prints as.
        (RuntimeValue::Vector(items), RuntimeValue::Integer(i)) if vector_subscript_enabled() => {
            let len = items.len() as i64;
            let resolved = if *i < 0 { len + i } else { *i };
            if resolved < 0 || resolved >= len {
                RuntimeValue::Null
            } else {
                RuntimeValue::Float(items[resolved as usize] as f64)
            }
        }
        _ => RuntimeValue::Null,
    }
}

/// `NAMIDB_VECTOR_SUBSCRIPT=0`: `v[i]` on a typed vector is null (3.5.5).
fn vector_subscript_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("NAMIDB_VECTOR_SUBSCRIPT").as_deref(),
            Ok("0" | "false" | "off")
        )
    })
}

fn range_into(
    target: &RuntimeValue,
    from: Option<&RuntimeValue>,
    to: Option<&RuntimeValue>,
) -> RuntimeValue {
    // A null bound makes the slice null, as a null index does.
    if from.is_some_and(RuntimeValue::is_null) || to.is_some_and(RuntimeValue::is_null) {
        return RuntimeValue::Null;
    }
    match target {
        RuntimeValue::List(items) => {
            let len = items.len() as i64;
            let resolve = |v: Option<&RuntimeValue>, default: i64| -> i64 {
                match v {
                    Some(RuntimeValue::Integer(n)) => {
                        if *n < 0 {
                            (len + n).max(0)
                        } else {
                            (*n).min(len)
                        }
                    }
                    _ => default,
                }
            };
            let lo = resolve(from, 0);
            let hi = resolve(to, len);
            if lo >= hi {
                RuntimeValue::List(Vec::new())
            } else {
                RuntimeValue::List(items[lo as usize..hi as usize].to_vec())
            }
        }
        _ => RuntimeValue::Null,
    }
}

fn eval_unary(op: UnaryOp, v: &RuntimeValue, span: SourceSpan) -> Result<RuntimeValue, EvalError> {
    if v.is_null() {
        return Ok(RuntimeValue::Null);
    }
    Ok(match op {
        UnaryOp::Neg => match v {
            RuntimeValue::Integer(n) => {
                RuntimeValue::Integer(n.checked_neg().ok_or_else(|| integer_overflow(span))?)
            }
            RuntimeValue::Float(f) => RuntimeValue::Float(-*f),
            other => super::temporal::negate(other).unwrap_or(RuntimeValue::Null),
        },
        UnaryOp::Not => match v.as_bool() {
            Some(b) => RuntimeValue::Bool(!b),
            None => RuntimeValue::Null,
        },
    })
}

/// An integer result outside the 64-bit range: an error, as in Neo4j, rather
/// than a silently wrapped value.
fn integer_overflow(span: SourceSpan) -> EvalError {
    EvalError::new(
        "integer overflow: the result does not fit in a 64-bit integer",
        span,
    )
}

fn division_by_zero(span: SourceSpan) -> EvalError {
    EvalError::new("division by zero", span)
}

pub(crate) fn eval_binary(
    op: BinaryOp,
    a: &RuntimeValue,
    b: &RuntimeValue,
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    match op {
        // 3VL logical: special NULL handling.
        BinaryOp::And => match (a.as_bool(), b.as_bool()) {
            (Some(false), _) | (_, Some(false)) => Ok(RuntimeValue::Bool(false)),
            (Some(true), Some(true)) => Ok(RuntimeValue::Bool(true)),
            _ => Ok(RuntimeValue::Null),
        },
        BinaryOp::Or => match (a.as_bool(), b.as_bool()) {
            (Some(true), _) | (_, Some(true)) => Ok(RuntimeValue::Bool(true)),
            (Some(false), Some(false)) => Ok(RuntimeValue::Bool(false)),
            _ => Ok(RuntimeValue::Null),
        },
        BinaryOp::Xor => match (a.as_bool(), b.as_bool()) {
            (Some(x), Some(y)) => Ok(RuntimeValue::Bool(x ^ y)),
            _ => Ok(RuntimeValue::Null),
        },
        _ => {
            if a.is_null() || b.is_null() {
                return Ok(RuntimeValue::Null);
            }
            if let Some(result) = super::temporal::binary(op, a, b, span) {
                return result;
            }
            match op {
                BinaryOp::Add => arith(a, b, span, "+", i64::checked_add, |x, y| x + y, true),
                BinaryOp::Sub => arith(a, b, span, "-", i64::checked_sub, |x, y| x - y, false),
                BinaryOp::Mul => arith(a, b, span, "*", i64::checked_mul, |x, y| x * y, false),
                BinaryOp::Div => arith_div(a, b, span),
                // Truncated remainder (the sign of the dividend), as in
                // Neo4j: `-7 % 3` is -1. `i64::MIN % -1` is 0.
                BinaryOp::Mod => match (a, b) {
                    (RuntimeValue::Integer(_), RuntimeValue::Integer(0)) => {
                        Err(division_by_zero(span))
                    }
                    _ => arith(
                        a,
                        b,
                        span,
                        "%",
                        |x, y| Some(x.wrapping_rem(y)),
                        |x, y| x % y,
                        false,
                    ),
                },
                BinaryOp::Pow => arith_pow(a, b, span),
                BinaryOp::Eq => Ok(equals3(a, b).map_or(RuntimeValue::Null, RuntimeValue::Bool)),
                BinaryOp::Ne => {
                    Ok(equals3(a, b).map_or(RuntimeValue::Null, |e| RuntimeValue::Bool(!e)))
                }
                BinaryOp::Lt => order_cmp(a, b, |o| o == Ordering::Less),
                BinaryOp::Gt => order_cmp(a, b, |o| o == Ordering::Greater),
                BinaryOp::Le => order_cmp(a, b, |o| o != Ordering::Greater),
                BinaryOp::Ge => order_cmp(a, b, |o| o != Ordering::Less),
                BinaryOp::RegexMatch => regex_match(a, b, span),
                BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => unreachable!(),
            }
        }
    }
}

fn arith(
    a: &RuntimeValue,
    b: &RuntimeValue,
    span: SourceSpan,
    op_label: &'static str,
    f_int: impl Fn(i64, i64) -> Option<i64>,
    f_float: impl Fn(f64, f64) -> f64,
    string_concat: bool,
) -> Result<RuntimeValue, EvalError> {
    match (a, b) {
        (RuntimeValue::Integer(x), RuntimeValue::Integer(y)) => f_int(*x, *y)
            .map(RuntimeValue::Integer)
            .ok_or_else(|| integer_overflow(span)),
        (RuntimeValue::Float(x), RuntimeValue::Float(y)) => {
            Ok(RuntimeValue::Float(f_float(*x, *y)))
        }
        (RuntimeValue::Integer(x), RuntimeValue::Float(y)) => {
            Ok(RuntimeValue::Float(f_float(*x as f64, *y)))
        }
        (RuntimeValue::Float(x), RuntimeValue::Integer(y)) => {
            Ok(RuntimeValue::Float(f_float(*x, *y as f64)))
        }
        (RuntimeValue::String(x), RuntimeValue::String(y)) if string_concat => {
            // One allocation of the exact size (`format!` grew the buffer
            // once more for the second operand).
            let mut out = String::with_capacity(x.len().saturating_add(y.len()));
            out.push_str(x);
            out.push_str(y);
            Ok(RuntimeValue::String(out))
        }
        // List `+` follows Cypher: list + list concatenates, list + element
        // appends, element + list prepends. These arms sit before the mixed
        // string arms so `'a' + [1]` is a list, not a string.
        (RuntimeValue::List(xs), RuntimeValue::List(ys)) if string_concat => {
            let mut out = xs.clone();
            out.extend_from_slice(ys);
            Ok(RuntimeValue::List(out))
        }
        (RuntimeValue::List(xs), y) if string_concat => {
            let mut out = xs.clone();
            out.push(y.clone());
            Ok(RuntimeValue::List(out))
        }
        (x, RuntimeValue::List(ys)) if string_concat => {
            let mut out = Vec::with_capacity(ys.len() + 1);
            out.push(x.clone());
            out.extend_from_slice(ys);
            Ok(RuntimeValue::List(out))
        }
        // String + scalar coerces; string + structural value (map, node,
        // relationship, ...) is a type error — the old fallback rendered the
        // internal Debug representation into the result, silently corrupting
        // data instead of failing.
        (RuntimeValue::String(x), other) if string_concat => match scalar_to_string(other) {
            Some(rendered) => Ok(RuntimeValue::String(format!("{x}{rendered}"))),
            None => Err(EvalError::new(
                format!(
                    "cannot apply `{}` between {} and {}",
                    op_label,
                    a.type_name(),
                    b.type_name()
                ),
                span,
            )),
        },
        (other, RuntimeValue::String(y)) if string_concat => match scalar_to_string(other) {
            Some(rendered) => Ok(RuntimeValue::String(format!("{rendered}{y}"))),
            None => Err(EvalError::new(
                format!(
                    "cannot apply `{}` between {} and {}",
                    op_label,
                    a.type_name(),
                    b.type_name()
                ),
                span,
            )),
        },
        _ => Err(EvalError::new(
            format!(
                "cannot apply `{}` between {} and {}",
                op_label,
                a.type_name(),
                b.type_name()
            ),
            span,
        )),
    }
}

fn arith_div(
    a: &RuntimeValue,
    b: &RuntimeValue,
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    match (a, b) {
        (RuntimeValue::Integer(_), RuntimeValue::Integer(0)) => Err(division_by_zero(span)),
        (RuntimeValue::Integer(x), RuntimeValue::Integer(y)) => x
            .checked_div(*y)
            .map(RuntimeValue::Integer)
            .ok_or_else(|| integer_overflow(span)),
        (RuntimeValue::Float(x), RuntimeValue::Float(y)) => Ok(RuntimeValue::Float(x / y)),
        (RuntimeValue::Integer(x), RuntimeValue::Float(y)) => {
            Ok(RuntimeValue::Float(*x as f64 / *y))
        }
        (RuntimeValue::Float(x), RuntimeValue::Integer(y)) => {
            Ok(RuntimeValue::Float(*x / *y as f64))
        }
        _ => Err(EvalError::new(
            format!(
                "cannot apply `/` between {} and {}",
                a.type_name(),
                b.type_name()
            ),
            span,
        )),
    }
}

fn arith_pow(
    a: &RuntimeValue,
    b: &RuntimeValue,
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    let to_f64 = |v: &RuntimeValue| -> Option<f64> {
        match v {
            RuntimeValue::Integer(n) => Some(*n as f64),
            RuntimeValue::Float(f) => Some(*f),
            _ => None,
        }
    };
    match (to_f64(a), to_f64(b)) {
        (Some(x), Some(y)) => Ok(RuntimeValue::Float(x.powf(y))),
        _ => Err(EvalError::new(
            format!(
                "cannot apply `^` between {} and {}",
                a.type_name(),
                b.type_name()
            ),
            span,
        )),
    }
}

/// Scalar rendering for string `+` concatenation and `toString()`. Temporal
/// values render as ISO-8601 (mirroring what `date()`/`datetime()` parse).
/// Structural values (map, list, node, relationship, path, bytes, vectors)
/// return `None` so callers surface a type error instead of leaking the
/// internal Debug representation into query results.
fn scalar_to_string(v: &RuntimeValue) -> Option<String> {
    match v {
        RuntimeValue::Integer(n) => Some(n.to_string()),
        RuntimeValue::Float(f) => Some(float_to_string(*f)),
        RuntimeValue::Bool(b) => Some(b.to_string()),
        RuntimeValue::String(s) => Some(s.clone()),
        RuntimeValue::Date(days) => {
            let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).expect("epoch is valid");
            epoch
                .checked_add_signed(chrono::Duration::days(*days as i64))
                .map(|d| d.format("%Y-%m-%d").to_string())
        }
        RuntimeValue::DateTime(micros) => chrono::DateTime::from_timestamp_micros(*micros)
            .map(|dt| dt.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true)),
        RuntimeValue::Duration(_) | RuntimeValue::Time { .. } => super::temporal::render_iso(v),
        RuntimeValue::Point(p) => Some(p.to_cypher_string()),
        _ => None,
    }
}

/// A float as Cypher prints it (`toString`, string concatenation), the way
/// Neo4j does: always with a fraction (`1.0`), in scientific notation
/// outside `[1e-3, 1e7)` (`1.0E20`, `1.0E-7`), and `NaN` / `Infinity`.
pub(crate) fn float_to_string(f: f64) -> String {
    if f.is_nan() {
        return "NaN".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    let magnitude = f.abs();
    if magnitude == 0.0 || (1e-3..1e7).contains(&magnitude) {
        let plain = f.to_string();
        if plain.contains('.') {
            plain
        } else {
            format!("{plain}.0")
        }
    } else {
        // Rust's `{:e}` is the shortest round-trip mantissa: `1e20`,
        // `1.5e-7`.
        let sci = format!("{f:e}");
        let (mantissa, exponent) = sci.split_once('e').expect("`{:e}` has an exponent");
        if mantissa.contains('.') {
            format!("{mantissa}E{exponent}")
        } else {
            format!("{mantissa}.0E{exponent}")
        }
    }
}

/// Cypher value equality after NULL propagation has been handled by the
/// caller. Kept crate-visible so point-lookup fallbacks can confirm decoded
/// storage candidates with exactly the same numeric coercion rules as `=`.
pub(crate) fn is_equal(a: &RuntimeValue, b: &RuntimeValue) -> bool {
    equals3(a, b) == Some(true)
}

/// Cypher `=` in three-valued logic: `None` is null. A null operand gives
/// null; lists compare element by element and maps key by key, so a null
/// inside them makes the answer null unless another element already
/// differs (`[1, null] = [1, null]` is null, `[1, null] = [2, null]` is
/// false). Numbers compare by value across integer and float, exactly:
/// `9007199254740993 = 9007199254740992.0` is false.
pub(crate) fn equals3(a: &RuntimeValue, b: &RuntimeValue) -> Option<bool> {
    match (a, b) {
        (RuntimeValue::Null, _) | (_, RuntimeValue::Null) => None,
        (RuntimeValue::Integer(x), RuntimeValue::Integer(y)) => Some(x == y),
        (RuntimeValue::Float(x), RuntimeValue::Float(y)) => Some(x == y),
        (RuntimeValue::Integer(x), RuntimeValue::Float(y))
        | (RuntimeValue::Float(y), RuntimeValue::Integer(x)) => {
            Some(int_float_cmp(*x, *y) == Some(Ordering::Equal))
        }
        (RuntimeValue::Bool(x), RuntimeValue::Bool(y)) => Some(x == y),
        (RuntimeValue::String(x), RuntimeValue::String(y)) => Some(x == y),
        (RuntimeValue::Bytes(x), RuntimeValue::Bytes(y)) => Some(x == y),
        (RuntimeValue::List(x), RuntimeValue::List(y)) => {
            if x.len() != y.len() {
                return Some(false);
            }
            let mut unknown = false;
            for (p, q) in x.iter().zip(y) {
                match equals3(p, q) {
                    Some(false) => return Some(false),
                    None => unknown = true,
                    Some(true) => {}
                }
            }
            (!unknown).then_some(true)
        }
        (RuntimeValue::Map(x), RuntimeValue::Map(y)) => {
            if x.len() != y.len() || x.keys().zip(y.keys()).any(|(p, q)| p != q) {
                return Some(false);
            }
            let mut unknown = false;
            for (p, q) in x.values().zip(y.values()) {
                match equals3(p, q) {
                    Some(false) => return Some(false),
                    None => unknown = true,
                    Some(true) => {}
                }
            }
            (!unknown).then_some(true)
        }
        (RuntimeValue::Node(x), RuntimeValue::Node(y)) => Some(x.id == y.id),
        (RuntimeValue::Rel(x), RuntimeValue::Rel(y)) => Some(x.same_identity(y)),
        (RuntimeValue::Date(x), RuntimeValue::Date(y)) => Some(x == y),
        (RuntimeValue::DateTime(x), RuntimeValue::DateTime(y)) => Some(x == y),
        (x, y) => Some(super::temporal::equals(x, y).unwrap_or(false)),
    }
}

/// Exact order of an integer and a float (no rounding of the integer to
/// f64): `None` when the float is NaN.
fn int_float_cmp(x: i64, y: f64) -> Option<Ordering> {
    if y.is_nan() {
        return None;
    }
    // Every i64 lies in [-2^63, 2^63); compare the float against that range
    // first, then exactly against the integer through i128.
    const TWO_63: f64 = 9_223_372_036_854_775_808.0;
    if y >= TWO_63 {
        return Some(Ordering::Less);
    }
    if y < -TWO_63 {
        return Some(Ordering::Greater);
    }
    let t = y.trunc();
    let ti = t as i64; // exact: |t| < 2^63
    match x.cmp(&ti) {
        Ordering::Equal => {
            let frac = y - t;
            Some(if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            })
        }
        other => Some(other),
    }
}

fn order_cmp(
    a: &RuntimeValue,
    b: &RuntimeValue,
    predicate: impl Fn(Ordering) -> bool,
) -> Result<RuntimeValue, EvalError> {
    Ok(match compare3(a, b) {
        Comparison::Ordered(o) => RuntimeValue::Bool(predicate(o)),
        Comparison::False => RuntimeValue::Bool(false),
        Comparison::Null => RuntimeValue::Null,
    })
}

/// Outcome of an ordering comparison (`<`, `<=`, `>`, `>=`).
enum Comparison {
    Ordered(Ordering),
    /// Comparable types without an order between these values: a NaN
    /// against a number. Every ordering comparison is false.
    False,
    /// Incomparable types, or a null: the comparison is null.
    Null,
}

fn compare3(a: &RuntimeValue, b: &RuntimeValue) -> Comparison {
    let is_nan = |v: &RuntimeValue| matches!(v, RuntimeValue::Float(f) if f.is_nan());
    let is_number =
        |v: &RuntimeValue| matches!(v, RuntimeValue::Integer(_) | RuntimeValue::Float(_));
    if (is_nan(a) && is_number(b)) || (is_nan(b) && is_number(a)) {
        return Comparison::False;
    }
    if let (RuntimeValue::List(x), RuntimeValue::List(y)) = (a, b) {
        // Lexicographic: the first element pair that is not equal decides.
        for (p, q) in x.iter().zip(y) {
            match compare3(p, q) {
                Comparison::Ordered(Ordering::Equal) => {}
                decided => return nested(decided),
            }
        }
        return Comparison::Ordered(x.len().cmp(&y.len()));
    }
    if let (RuntimeValue::Map(x), RuntimeValue::Map(y)) = (a, b) {
        if map_order_legacy() {
            return Comparison::Null;
        }
        // Neo4j 5: the smaller map first; between maps of one size the
        // sorted key lists decide, then the values in key order, the first
        // pair that is not equal deciding as in a list.
        if x.len() != y.len() {
            return Comparison::Ordered(x.len().cmp(&y.len()));
        }
        if let Some(o) = x
            .keys()
            .zip(y.keys())
            .map(|(p, q)| p.cmp(q))
            .find(|o| o.is_ne())
        {
            return Comparison::Ordered(o);
        }
        for (p, q) in x.values().zip(y.values()) {
            match compare3(p, q) {
                Comparison::Ordered(Ordering::Equal) => {}
                decided => return nested(decided),
            }
        }
        return Comparison::Ordered(Ordering::Equal);
    }
    match compare(a, b) {
        Some(o) => Comparison::Ordered(o),
        None => Comparison::Null,
    }
}

fn compare(a: &RuntimeValue, b: &RuntimeValue) -> Option<Ordering> {
    match (a, b) {
        (RuntimeValue::Null, _) | (_, RuntimeValue::Null) => None,
        (RuntimeValue::Integer(x), RuntimeValue::Integer(y)) => Some(x.cmp(y)),
        (RuntimeValue::Float(x), RuntimeValue::Float(y)) => x.partial_cmp(y),
        (RuntimeValue::Integer(x), RuntimeValue::Float(y)) => int_float_cmp(*x, *y),
        (RuntimeValue::Float(x), RuntimeValue::Integer(y)) => {
            int_float_cmp(*y, *x).map(Ordering::reverse)
        }
        (RuntimeValue::String(x), RuntimeValue::String(y)) => Some(x.cmp(y)),
        (RuntimeValue::Bool(x), RuntimeValue::Bool(y)) => Some(x.cmp(y)),
        (RuntimeValue::Date(x), RuntimeValue::Date(y)) => Some(x.cmp(y)),
        (RuntimeValue::DateTime(x), RuntimeValue::DateTime(y)) => Some(x.cmp(y)),
        (RuntimeValue::List(_), RuntimeValue::List(_))
        | (RuntimeValue::Map(_), RuntimeValue::Map(_)) => match compare3(a, b) {
            Comparison::Ordered(o) => Some(o),
            _ => None,
        },
        (x, y) => super::temporal::compare(x, y),
    }
}

/// `NAMIDB_MAP_ORDER_LEGACY=1` restores the 3.6 rules: `<` between two
/// maps is null, a NaN against a number inside a list compares false, and
/// `ORDER BY` / `min` / `max` order maps key-value pair by pair.
fn map_order_legacy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("NAMIDB_MAP_ORDER_LEGACY").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "on" | "true" | "yes"
            )
        })
    })
}

/// An element comparison inside a list or a map: a NaN against a number
/// there makes the whole comparison null, as in Neo4j 5 (`[0.0/0] < [1]`
/// is null while `0.0/0 < 1` is false).
fn nested(decided: Comparison) -> Comparison {
    match decided {
        Comparison::False if !map_order_legacy() => Comparison::Null,
        other => other,
    }
}

/// Public comparator used by Sort/TopN: the openCypher global order, a
/// total order over every value. Values of different types order by type
/// (map, node, relationship, list, path, datetime, date, time, local time,
/// duration, point, string, boolean, number, then null), numbers by value
/// across integer and float (NaN after every other number), lists element
/// by element. NULL is larger than any value, so it appears LAST in
/// ascending order and FIRST in descending order.
pub fn order_for_sort(a: &RuntimeValue, b: &RuntimeValue, direction_desc: bool) -> Ordering {
    let base = orderability(a, b);
    if direction_desc {
        base.reverse()
    } else {
        base
    }
}

fn order_rank(v: &RuntimeValue) -> u8 {
    match v {
        RuntimeValue::Map(_) => 0,
        RuntimeValue::Node(_) => 1,
        RuntimeValue::Rel(_) => 2,
        RuntimeValue::List(_) | RuntimeValue::Vector(_) | RuntimeValue::Vector8 { .. } => 3,
        RuntimeValue::Path(_) => 4,
        RuntimeValue::DateTime(_) => 5,
        RuntimeValue::Date(_) => 7,
        RuntimeValue::Time {
            offset: Some(_), ..
        } => 8,
        RuntimeValue::Time { offset: None, .. } => 9,
        RuntimeValue::Duration(_) => 10,
        RuntimeValue::Point(_) => 11,
        RuntimeValue::String(_) => 12,
        RuntimeValue::Bool(_) => 13,
        RuntimeValue::Integer(_) | RuntimeValue::Float(_) => 14,
        RuntimeValue::Bytes(_) => 15,
        RuntimeValue::Null => 16,
    }
}

/// The global order behind [`order_for_sort`] (ascending).
pub(crate) fn orderability(a: &RuntimeValue, b: &RuntimeValue) -> Ordering {
    let (ra, rb) = (order_rank(a), order_rank(b));
    if ra != rb {
        return ra.cmp(&rb);
    }
    match (a, b) {
        (RuntimeValue::Float(x), RuntimeValue::Float(y)) if x.is_nan() || y.is_nan() => {
            x.is_nan().cmp(&y.is_nan())
        }
        (RuntimeValue::Float(x), _) if x.is_nan() => Ordering::Greater,
        (_, RuntimeValue::Float(y)) if y.is_nan() => Ordering::Less,
        (RuntimeValue::List(x), RuntimeValue::List(y)) => {
            for (p, q) in x.iter().zip(y) {
                match orderability(p, q) {
                    Ordering::Equal => {}
                    decided => return decided,
                }
            }
            x.len().cmp(&y.len())
        }
        (RuntimeValue::Map(x), RuntimeValue::Map(y)) if map_order_legacy() => {
            for ((kx, vx), (ky, vy)) in x.iter().zip(y) {
                match kx.cmp(ky).then_with(|| orderability(vx, vy)) {
                    Ordering::Equal => {}
                    decided => return decided,
                }
            }
            x.len().cmp(&y.len())
        }
        // As the `<` of maps (Neo4j 5): size, then the sorted key lists,
        // then the values in key order.
        (RuntimeValue::Map(x), RuntimeValue::Map(y)) => x
            .len()
            .cmp(&y.len())
            .then_with(|| x.keys().cmp(y.keys()))
            .then_with(|| {
                for (vx, vy) in x.values().zip(y.values()) {
                    match orderability(vx, vy) {
                        Ordering::Equal => {}
                        decided => return decided,
                    }
                }
                Ordering::Equal
            }),
        (RuntimeValue::Path(x), RuntimeValue::Path(y)) => {
            for (p, q) in x.iter().zip(y) {
                match orderability(p, q) {
                    Ordering::Equal => {}
                    decided => return decided,
                }
            }
            x.len().cmp(&y.len())
        }
        _ => compare(a, b).unwrap_or(Ordering::Equal),
    }
}

// 3.6 c-plan
/// `item IN [literal, ...]` without building the list: a long literal list
/// (a procedure `filter: {k: [...]}` becomes one) was materialised, every
/// string cloned, once per evaluated row. Compares exactly as [`is_equal`]
/// over [`literal_to_runtime`] does; `None` (evaluate the list) for a short
/// list, a non-literal element or an item that is not a number, string or
/// boolean.
pub(crate) fn eval_in_literals(item: &RuntimeValue, items: &[Expression]) -> Option<RuntimeValue> {
    if items.len() < crate::exec::in_sets::MIN_SET_LEN
        || !crate::exec::plan_limits::enabled(crate::exec::plan_limits::Switch::InParamSets)
        || !matches!(
            item,
            RuntimeValue::Integer(_)
                | RuntimeValue::Float(_)
                | RuntimeValue::String(_)
                | RuntimeValue::Bool(_)
        )
    {
        return None;
    }
    let mut has_null = false;
    let mut hit = false;
    for element in items {
        let ExpressionKind::Literal(literal) = &element.kind else {
            return None;
        };
        if hit {
            continue;
        }
        hit = match (item, literal) {
            (_, Literal::Null) => {
                has_null = true;
                false
            }
            (RuntimeValue::Integer(x), Literal::Integer(y)) => x == y,
            (RuntimeValue::Integer(x), Literal::Float(y)) => (*x as f64) == *y,
            (RuntimeValue::Float(x), Literal::Float(y)) => x == y,
            (RuntimeValue::Float(x), Literal::Integer(y)) => (*y as f64) == *x,
            (RuntimeValue::Bool(x), Literal::Boolean(y)) => x == y,
            (RuntimeValue::String(x), Literal::String(y)) => x == y,
            _ => false,
        };
    }
    Some(if hit {
        RuntimeValue::Bool(true)
    } else if has_null {
        RuntimeValue::Null
    } else {
        RuntimeValue::Bool(false)
    })
}

pub(crate) fn eval_in(item: &RuntimeValue, list: &RuntimeValue) -> RuntimeValue {
    // Nothing is in the empty list, null included.
    if matches!(list, RuntimeValue::List(items) if items.is_empty()) {
        return RuntimeValue::Bool(false);
    }
    if item.is_null() || list.is_null() {
        return RuntimeValue::Null;
    }
    match list {
        RuntimeValue::List(items) => {
            let mut has_null = false;
            for v in items {
                // `[1, null] IN [[1, null]]` is null, not false.
                match equals3(item, v) {
                    Some(true) => return RuntimeValue::Bool(true),
                    Some(false) => {}
                    None => has_null = true,
                }
            }
            if has_null {
                RuntimeValue::Null
            } else {
                RuntimeValue::Bool(false)
            }
        }
        _ => RuntimeValue::Null,
    }
}

fn eval_string_test(op: StringOp, a: &RuntimeValue, b: &RuntimeValue) -> RuntimeValue {
    match (a, b) {
        (RuntimeValue::Null, _) | (_, RuntimeValue::Null) => RuntimeValue::Null,
        (RuntimeValue::String(s), RuntimeValue::String(p)) => RuntimeValue::Bool(match op {
            StringOp::StartsWith => s.starts_with(p.as_str()),
            StringOp::EndsWith => s.ends_with(p.as_str()),
            StringOp::Contains => s.contains(p.as_str()),
        }),
        _ => RuntimeValue::Null,
    }
}

/// Cypher `=~`: whole-string regular-expression match, following Neo4j
/// semantics where the pattern must match the *entire* string (like Java's
/// `String.matches`), not a substring. The pattern is anchored with
/// `^(?:…)$` so a top-level alternation (`a|b`) still binds under both
/// anchors; redundant user anchors are harmless. Returns Null when either
/// operand is not a string, and raises an error for an invalid pattern
/// rather than silently matching nothing.
fn regex_match(
    a: &RuntimeValue,
    b: &RuntimeValue,
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    let (subject, pattern) = match (a, b) {
        (RuntimeValue::String(s), RuntimeValue::String(p)) => (s, p),
        _ => return Ok(RuntimeValue::Null),
    };
    let re = Regex::new(&format!("^(?:{})$", pattern)).map_err(|e| {
        EvalError::new(
            format!("invalid regular expression `{}`: {}", pattern, e),
            span,
        )
    })?;
    Ok(RuntimeValue::Bool(re.is_match(subject)))
}

/// Key under which two values are Cypher-equal exactly when their keys are
/// equal; `None` for values without one (compared pairwise instead).
fn in_key(value: &RuntimeValue) -> Option<String> {
    const EXACT: f64 = 9_007_199_254_740_992.0; // 2^53
    match value {
        RuntimeValue::String(s) => Some(format!("s{s}")),
        RuntimeValue::Bool(b) => Some(format!("b{b}")),
        RuntimeValue::Integer(i) if (*i as f64).abs() < EXACT => Some(format!("n{i}")),
        RuntimeValue::Float(f) if f.is_finite() && f.fract() == 0.0 && f.abs() < EXACT => {
            Some(format!("n{}", *f as i64))
        }
        RuntimeValue::Float(f) if f.is_finite() && f.fract() != 0.0 => {
            Some(format!("f{}", f.to_bits()))
        }
        RuntimeValue::Date(d) => Some(format!("D{d}")),
        RuntimeValue::DateTime(t) => Some(format!("T{t}")),
        _ => None,
    }
}

/// `__in_keys`: distinct (by Cypher equality) non-null elements, in order.
fn distinct_in_keys(items: &[RuntimeValue]) -> Vec<RuntimeValue> {
    let mut seen = std::collections::HashSet::new();
    let mut unkeyed: Vec<usize> = Vec::new();
    let mut out: Vec<RuntimeValue> = Vec::new();
    for item in items {
        if item.is_null() {
            continue;
        }
        let fresh = match in_key(item) {
            Some(key) => !unkeyed.iter().any(|&i| is_equal(&out[i], item)) && seen.insert(key),
            None => !out.iter().any(|kept| is_equal(kept, item)),
        };
        if fresh {
            if in_key(item).is_none() {
                unkeyed.push(out.len());
            }
            out.push(item.clone());
        }
    }
    out
}

fn call_scalar_function(
    name: &str,
    args: &[&RuntimeValue],
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    match name {
        // --- Identity / graph projection
        "id" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Node(n) => RuntimeValue::String(n.id.to_string()),
            RuntimeValue::Rel(r) => RuntimeValue::String(r.legacy_id()),
            _ => RuntimeValue::Null,
        }),
        // `elementId()` returns the exact id string the Bolt layer emits
        // as `element_id`, so a GUI's `WHERE elementId(x) = $id` (G.V()'s
        // node/edge fetch and expand) round-trips. Nodes: the UUID;
        // relationships: the synthetic `<type>-<src>-><dst>` form. These
        // mirror `uuid_to_bolt_ids` / `synthetic_edge_id` in namidb-bolt.
        // Internal (the leading space never appears in a user query): the
        // id of a relationship's start or end node, which lowering hands to
        // a `NodeById` lookup to answer `startNode(r)` / `endNode(r)`.
        " startnodeid" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Rel(r) => RuntimeValue::String(r.src.to_string()),
            _ => RuntimeValue::Null,
        }),
        " endnodeid" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Rel(r) => RuntimeValue::String(r.dst.to_string()),
            _ => RuntimeValue::Null,
        }),
        "elementid" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Node(n) => RuntimeValue::String(n.id.to_string()),
            RuntimeValue::Rel(r) => RuntimeValue::String(r.element_id()),
            _ => RuntimeValue::Null,
        }),
        "labels" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Node(n) => RuntimeValue::List(
                n.labels
                    .iter()
                    .map(|l| RuntimeValue::String(l.clone()))
                    .collect(),
            ),
            _ => RuntimeValue::Null,
        }),
        "type" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Rel(r) => RuntimeValue::String(r.edge_type.clone()),
            _ => RuntimeValue::Null,
        }),
        "keys" => single_arg(name, args, span).map(|v| {
            let keys: Vec<String> = match v {
                RuntimeValue::Node(n) => n.properties.keys().map(str::to_owned).collect(),
                RuntimeValue::Rel(r) => r.properties.keys().cloned().collect(),
                RuntimeValue::Map(m) => m.keys().cloned().collect(),
                _ => return RuntimeValue::Null,
            };
            RuntimeValue::List(
                keys.into_iter()
                    .map(RuntimeValue::String)
                    .collect::<Vec<_>>(),
            )
        }),
        "properties" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Node(n) => RuntimeValue::Map(n.properties.to_btree_map()),
            RuntimeValue::Rel(r) => RuntimeValue::Map(r.properties.clone()),
            RuntimeValue::Map(m) => RuntimeValue::Map(m.clone()),
            _ => RuntimeValue::Null,
        }),
        // 3.6 fcy: map projection `n { .a, key: expr, .* }`, desugared by the
        // parser to `__map_project(n, <include all>, {entries})`.
        crate::parser::grammar::MAP_PROJECT_FN => eval_map_projection(args, span),

        // --- Path element functions (RFC-004). A path is the alternating
        // sequence `[Node, Rel, Node, Rel, ..., Node]`; `nodes` returns the node
        // elements (even positions), `relationships` the rel elements (odd
        // positions). NULL padding from shortestPath is dropped so the lists
        // stay well-typed for downstream `[x IN nodes(p) WHERE ...]` filtering.
        "nodes" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Path(items) => RuntimeValue::List(
                items
                    .iter()
                    .step_by(2)
                    .filter(|x| matches!(x, RuntimeValue::Node(_)))
                    .cloned()
                    .collect(),
            ),
            _ => RuntimeValue::Null,
        }),
        "relationships" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Path(items) => RuntimeValue::List(
                items
                    .iter()
                    .skip(1)
                    .step_by(2)
                    .filter(|x| matches!(x, RuntimeValue::Rel(_)))
                    .cloned()
                    .collect(),
            ),
            _ => RuntimeValue::Null,
        }),

        // --- Collection ops
        "size" | "length" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::String(s) => RuntimeValue::Integer(s.chars().count() as i64),
            RuntimeValue::List(items) => RuntimeValue::Integer(items.len() as i64),
            RuntimeValue::Map(m) => RuntimeValue::Integer(m.len() as i64),
            // A vector's size is its dimension, so `size(n.embedding)` answers
            // "how many dimensions" without a dedicated builtin.
            RuntimeValue::Vector(v) => RuntimeValue::Integer(v.len() as i64),
            RuntimeValue::Vector8 { codes, .. } => RuntimeValue::Integer(codes.len() as i64),
            // Path is `[Node, Rel, Node, Rel, ..., Node]` so the
            // relationship count is `(len - 1) / 2`. The shortestPath
            // lower fills missing rel/target bindings with NULL,
            // which still preserves the position-based count.
            RuntimeValue::Path(items) if !items.is_empty() => {
                RuntimeValue::Integer((items.len() as i64 - 1) / 2)
            }
            _ => RuntimeValue::Null,
        }),
        "head" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::List(items) => items.first().cloned().unwrap_or(RuntimeValue::Null),
            _ => RuntimeValue::Null,
        }),
        "last" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::List(items) => items.last().cloned().unwrap_or(RuntimeValue::Null),
            _ => RuntimeValue::Null,
        }),
        "tail" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::List(items) if !items.is_empty() => {
                RuntimeValue::List(items[1..].to_vec())
            }
            RuntimeValue::List(_) => RuntimeValue::List(Vec::new()),
            _ => RuntimeValue::Null,
        }),
        "coalesce" => {
            for a in args {
                if !a.is_null() {
                    return Ok((*a).clone());
                }
            }
            Ok(RuntimeValue::Null)
        }
        "range" => range_fn(args, span),

        // --- String functions
        // `lower` / `upper` are the GQL names of `toLower` / `toUpper`.
        "tolower" | "lower" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::String(s) => RuntimeValue::String(s.to_lowercase()),
            _ => RuntimeValue::Null,
        }),
        "normalize" if args.len() == 1 || args.len() == 2 => normalize_fn(args, span),
        "valuetype" => single_arg(name, args, span)
            .map(|v| RuntimeValue::String(super::value_type::value_type(v))),
        "char_length" | "character_length" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::String(s) => RuntimeValue::Integer(s.chars().count() as i64),
            _ => RuntimeValue::Null,
        }),
        "isempty" => single_arg(name, args, span).and_then(|v| match v {
            RuntimeValue::Null => Ok(RuntimeValue::Null),
            RuntimeValue::String(s) => Ok(RuntimeValue::Bool(s.is_empty())),
            RuntimeValue::List(items) => Ok(RuntimeValue::Bool(items.is_empty())),
            RuntimeValue::Map(m) => Ok(RuntimeValue::Bool(m.is_empty())),
            other => Err(EvalError::new(
                format!(
                    "isEmpty() expects a string, list or map, got {}",
                    other.type_name()
                ),
                span,
            )),
        }),
        // `toStringList(list)` and siblings: the element conversion, with
        // null for an element that does not convert.
        "tostringlist" | "tointegerlist" | "tofloatlist" | "tobooleanlist" => {
            let element_fn = &name[..name.len() - "list".len()];
            single_arg(name, args, span).and_then(|v| match v {
                RuntimeValue::Null => Ok(RuntimeValue::Null),
                RuntimeValue::List(items) => Ok(RuntimeValue::List(
                    items
                        .iter()
                        .map(|item| {
                            call_scalar_function(element_fn, &[item], span)
                                .unwrap_or(RuntimeValue::Null)
                        })
                        .collect(),
                )),
                other => Err(EvalError::new(
                    format!("{name}() expects a list, got {}", other.type_name()),
                    span,
                )),
            })
        }
        "btrim" if args.len() == 2 => match (args[0], args[1]) {
            (RuntimeValue::String(s), RuntimeValue::String(chars)) => {
                Ok(RuntimeValue::String(btrim_chars(s, chars).to_string()))
            }
            _ => Ok(RuntimeValue::Null),
        },
        "btrim" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::String(s) => RuntimeValue::String(s.trim().to_string()),
            _ => RuntimeValue::Null,
        }),
        "toupper" | "upper" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::String(s) => RuntimeValue::String(s.to_uppercase()),
            _ => RuntimeValue::Null,
        }),
        "trim" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::String(s) => RuntimeValue::String(s.trim().to_string()),
            _ => RuntimeValue::Null,
        }),
        "ltrim" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::String(s) => RuntimeValue::String(s.trim_start().to_string()),
            _ => RuntimeValue::Null,
        }),
        "rtrim" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::String(s) => RuntimeValue::String(s.trim_end().to_string()),
            _ => RuntimeValue::Null,
        }),
        // `reverse` flips a string (by character) or a list.
        "reverse" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::String(s) => RuntimeValue::String(s.chars().rev().collect()),
            RuntimeValue::List(items) => RuntimeValue::List(items.iter().rev().cloned().collect()),
            _ => RuntimeValue::Null,
        }),
        "left" => str_left_right(args, span, true),
        "right" => str_left_right(args, span, false),
        "substring" => str_substring(args, span),
        "replace" => str_replace(args, span),
        "split" => str_split(args, span),
        "tostring" => single_arg(name, args, span).and_then(|v| match v {
            RuntimeValue::Null => Ok(RuntimeValue::Null),
            other => match scalar_to_string(other) {
                Some(rendered) => Ok(RuntimeValue::String(rendered)),
                None => Err(EvalError::new(
                    format!(
                        "toString() expects a scalar value, got {}",
                        other.type_name()
                    ),
                    span,
                )),
            },
        }),
        "tointeger" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Integer(n) => RuntimeValue::Integer(*n),
            RuntimeValue::Float(f) => RuntimeValue::Integer(*f as i64),
            // A decimal string truncates like the float it spells:
            // `toInteger('4.7')` is 4.
            RuntimeValue::String(s) => match s.trim().parse::<i64>() {
                Ok(n) => RuntimeValue::Integer(n),
                Err(_) => match s.trim().parse::<f64>() {
                    Ok(f) if f.is_finite() && f.abs() < 9.223_372_036_854_776e18 => {
                        RuntimeValue::Integer(f as i64)
                    }
                    _ => RuntimeValue::Null,
                },
            },
            RuntimeValue::Bool(b) => RuntimeValue::Integer(if *b { 1 } else { 0 }),
            _ => RuntimeValue::Null,
        }),
        "tofloat" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Float(f) => RuntimeValue::Float(*f),
            RuntimeValue::Integer(n) => RuntimeValue::Float(*n as f64),
            RuntimeValue::String(s) => match s.trim().parse::<f64>() {
                Ok(f) => RuntimeValue::Float(f),
                Err(_) => RuntimeValue::Null,
            },
            _ => RuntimeValue::Null,
        }),
        // `toBoolean`: parse "true"/"false" (any case), pass a Bool through,
        // and map 0/1; anything else is Null (Cypher `toBooleanOrNull`).
        "toboolean" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Bool(b) => RuntimeValue::Bool(*b),
            RuntimeValue::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" => RuntimeValue::Bool(true),
                "false" => RuntimeValue::Bool(false),
                _ => RuntimeValue::Null,
            },
            RuntimeValue::Integer(0) => RuntimeValue::Bool(false),
            RuntimeValue::Integer(1) => RuntimeValue::Bool(true),
            _ => RuntimeValue::Null,
        }),

        // --- Numeric
        "abs" => single_arg(name, args, span).and_then(|v| match v {
            RuntimeValue::Integer(n) => n
                .checked_abs()
                .map(RuntimeValue::Integer)
                .ok_or_else(|| integer_overflow(span)),
            RuntimeValue::Float(f) => Ok(RuntimeValue::Float(f.abs())),
            _ => Ok(RuntimeValue::Null),
        }),
        // `round`/`floor`/`ceil`/`sqrt` always return a Float, matching
        // Neo4j; an integer argument is promoted first.
        // One-argument `round` rounds a half towards positive infinity, as
        // Neo4j does: `round(-2.5)` is -2.0, `round(2.5)` is 3.0. A zero
        // result is a positive zero (`round(-0.4)` is 0.0, not -0.0), as the
        // integer Neo4j rounds to is.
        "round" if args.len() <= 1 => single_arg(name, args, span).map(|v| {
            num_to_float(v, |x| {
                let r = x.round();
                let r = if (r - x).abs() == 0.5 { x.ceil() } else { r };
                r + 0.0
            })
        }),
        "floor" => single_arg(name, args, span).map(|v| num_to_float(v, f64::floor)),
        "ceil" => single_arg(name, args, span).map(|v| num_to_float(v, f64::ceil)),
        "sqrt" => single_arg(name, args, span).map(|v| num_to_float(v, f64::sqrt)),
        // `sign` returns -1, 0 or 1 as an Integer.
        "sign" => single_arg(name, args, span).map(|v| match v {
            RuntimeValue::Integer(n) => RuntimeValue::Integer(n.signum()),
            RuntimeValue::Float(f) => RuntimeValue::Integer(if *f > 0.0 {
                1
            } else if *f < 0.0 {
                -1
            } else {
                0
            }),
            _ => RuntimeValue::Null,
        }),

        // --- Vector constructor
        // `vector([x, y, …])` lifts a numeric list into a first-class
        // `Vector(Vec<f32>)`, which round-trips through `runtime_to_core`
        // → `CoreValue::Vec` → Parquet column. Without this builtin, a
        // bare `[0.1, 0.2]` literal stays a `List` and the writer rejects
        // it with "only scalars are storable in v0".
        "vector" => {
            let v = single_arg(name, args, span)?;
            match v {
                RuntimeValue::Null => Ok(RuntimeValue::Null),
                RuntimeValue::Vector(items) => Ok(RuntimeValue::Vector(items.clone())),
                RuntimeValue::List(items) => {
                    let mut out = Vec::with_capacity(items.len());
                    for (idx, item) in items.iter().enumerate() {
                        let coerced = match item {
                            RuntimeValue::Float(f) => *f as f32,
                            RuntimeValue::Integer(n) => *n as f32,
                            other => {
                                return Err(EvalError::new(
                                    format!(
                                        "vector() requires numeric elements; got {} at index {}",
                                        other.type_name(),
                                        idx
                                    ),
                                    span,
                                ));
                            }
                        };
                        out.push(coerced);
                    }
                    Ok(RuntimeValue::Vector(out))
                }
                other => Err(EvalError::new(
                    format!(
                        "vector() requires a list of numbers; got {}",
                        other.type_name()
                    ),
                    span,
                )),
            }
        }

        // --- Vector similarity / distance
        // These power KNN over stored embeddings without a dedicated operator:
        // a query like
        //   MATCH (n:Note) WHERE n.embedding IS NOT NULL
        //   RETURN n ORDER BY cosine_similarity(n.embedding, $q) DESC LIMIT 10
        // expresses semantic search through the existing scan + sort + limit
        // path, with a WHERE on labels/properties acting as a pre-filter on the
        // candidate set. Each takes two operands that are a stored `Vector` or a
        // numeric `List` (so a `$param` array works without an explicit
        // `vector()` wrap). NULL in either operand propagates to NULL; a
        // dimension mismatch is a usage error.
        "cosine_similarity" | "dot_product" | "euclidean_distance" => {
            match vector_pair(name, args, span)? {
                None => Ok(RuntimeValue::Null),
                Some((a, b)) => Ok(match name {
                    "dot_product" => RuntimeValue::Float(vec_dot_f64(&a, &b)),
                    "euclidean_distance" => {
                        let sum: f64 = a
                            .iter()
                            .zip(&b)
                            .map(|(x, y)| {
                                let d = *x as f64 - *y as f64;
                                d * d
                            })
                            .sum();
                        RuntimeValue::Float(sum.sqrt())
                    }
                    // cosine_similarity: undefined (NULL) when EITHER vector has
                    // zero magnitude (the denominator |a|·|b| would be zero). NULL
                    // is 3VL-correct: a `>= threshold` test on it is NULL (never
                    // true), so a zero-magnitude row drops from a KNN result. This
                    // is the single contract three places enforce together — the
                    // flat fallback `vector_score` (also drops via `None`), the
                    // index build `build_body` (skips all-zero cosine vectors), and
                    // `try_index_search`'s zero-query guard (falls back to flat) —
                    // so the indexed path returns the SAME rows as this builtin.
                    _ => {
                        let na = vec_dot_f64(&a, &a).sqrt();
                        let nb = vec_dot_f64(&b, &b).sqrt();
                        if na == 0.0 || nb == 0.0 {
                            RuntimeValue::Null
                        } else {
                            RuntimeValue::Float(vec_dot_f64(&a, &b) / (na * nb))
                        }
                    }
                }),
            }
        }

        // BM25 lexical relevance (hybrid search, Item 13 Layer B):
        // `bm25(document, query) -> Float`. NULL if either arg is NULL
        // (three-valued logic). See `exec::text_scoring`.
        "bm25" => match args {
            [RuntimeValue::Null, _] | [_, RuntimeValue::Null] => Ok(RuntimeValue::Null),
            [RuntimeValue::String(doc), RuntimeValue::String(query)] => Ok(RuntimeValue::Float(
                crate::exec::text_scoring::bm25_score(doc, query),
            )),
            _ => Err(EvalError::new(
                "bm25(document, query) expects two strings",
                span,
            )),
        },

        // --- Lowering helpers (internal)
        // Every element is bound (anonymous ones get internal names), so a
        // NULL element means an OPTIONAL MATCH found nothing: the path is NULL.
        "__path" if args.iter().any(|a| matches!(a, RuntimeValue::Null)) => Ok(RuntimeValue::Null),
        "__path" => Ok(RuntimeValue::Path(
            args.iter().map(|arg| (*arg).clone()).collect(),
        )),
        // 3.6 fpl: the distinct non-null elements of a list (an `IN` list a
        // correlated index lookup unwinds); anything else holds no element.
        "__in_keys" => match args {
            [RuntimeValue::List(items)] => Ok(RuntimeValue::List(distinct_in_keys(items))),
            [_] => Ok(RuntimeValue::List(Vec::new())),
            _ => Err(EvalError::new("__in_keys expects one argument", span)),
        },
        "__label_eq" => match args {
            // Label-membership test: `MATCH (n:A:B)` lowers to one
            // `__label_eq(n, "A")` per label, ANDed together. A node carrying
            // the label set {A, B, ...} passes iff it contains the asked label.
            [target, RuntimeValue::String(label)] => Ok(match target {
                RuntimeValue::Node(n) => RuntimeValue::Bool(n.labels.contains(label)),
                RuntimeValue::Null => RuntimeValue::Null,
                _ => RuntimeValue::Bool(false),
            }),
            _ => Err(EvalError::new("__label_eq expects (node, string)", span)),
        },

        // `timestamp()` — milliseconds since the Unix epoch. A common
        // Cypher helper for stamping writes (`SET n.updated = timestamp()`).
        // Evaluated per call from the wall clock.
        "timestamp" => {
            if !args.is_empty() {
                return Err(EvalError::new("timestamp() takes no arguments", span));
            }
            let ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);
            Ok(RuntimeValue::Integer(ms))
        }

        // `datetime()` — Cypher UTC datetime, microseconds since the epoch
        // (RuntimeValue::DateTime). Zero args returns the current instant
        // (like Neo4j/Memgraph `datetime()`); a single ISO-8601 / RFC3339
        // string parses to the same representation; NULL propagates.
        "datetime" | "localdatetime" => match args {
            [] => Ok(RuntimeValue::DateTime(now_micros())),
            [RuntimeValue::Null] => Ok(RuntimeValue::Null),
            [RuntimeValue::DateTime(m)] => Ok(RuntimeValue::DateTime(*m)),
            // 3.6: extended ISO forms, maps and dates (temporal module).
            [RuntimeValue::String(s)] => parse_iso_datetime(s, span).or_else(|error| {
                super::temporal::datetime_extended(name, &owned_args(args), span)
                    .unwrap_or(Err(error))
            }),
            _ => super::temporal::datetime_extended(name, &owned_args(args), span).unwrap_or_else(
                || {
                    Err(EvalError::new(
                        format!("{name}() takes no arguments or a single ISO-8601 string"),
                        span,
                    ))
                },
            ),
        },

        // `date()` — Cypher calendar date, days since the epoch
        // (RuntimeValue::Date). Zero args returns today (UTC); a single
        // `YYYY-MM-DD` string parses to the same; NULL propagates.
        "date" => match args {
            [] => Ok(RuntimeValue::Date((now_micros() / 86_400_000_000) as i32)),
            [RuntimeValue::Null] => Ok(RuntimeValue::Null),
            [RuntimeValue::Date(d)] => Ok(RuntimeValue::Date(*d)),
            // 3.6: extended ISO forms, maps and datetimes (temporal module).
            [RuntimeValue::String(s)] => parse_iso_date(s, span).or_else(|error| {
                super::temporal::date_extended(&owned_args(args), span).unwrap_or(Err(error))
            }),
            _ => super::temporal::date_extended(&owned_args(args), span).unwrap_or_else(|| {
                Err(EvalError::new(
                    "date() takes no arguments or a single YYYY-MM-DD string",
                    span,
                ))
            }),
        },

        // 3.6 value functions: durations / times, points, the numeric set.
        // The value-function modules take owned arguments; the integrated
        // evaluator passes borrowed ones, so they are cloned only here.
        _ => {
            let args = owned_args(args);
            super::temporal::call_function(name, &args, span)
                .or_else(|| super::spatial::call_function(name, &args, span))
                .or_else(|| super::math_fns::call_function(name, &args, span))
                .unwrap_or_else(|| {
                    Err(EvalError::unsupported(
                        format!("function `{}` is not supported in v0", name),
                        span,
                    ))
                })
        }
    }
}

/// The deepest nesting of lists and maps a list or map literal may build
/// (the literal itself is level 1). Values are built and consumed by
/// recursive code (serialisation over HTTP and Bolt, hashing for `DISTINCT`
/// and grouping, comparison, drop), so a value built level by level at run
/// time (`reduce(acc = [], i IN range(1, n) | [acc])`) aborted the process
/// past a few tens of thousands of levels (3.7.0 from 16,384 levels over
/// Bolt and 32,768 over HTTP). 32,768 keeps every value 3.7.0 answered.
pub const MAX_VALUE_NESTING: usize = 32_768;

/// Refuse a list or map literal whose elements `items` would make it nest
/// more than [`MAX_VALUE_NESTING`] levels: a typed statement error (HTTP
/// 400) instead of a stack overflow later. Iterative, and it only walks
/// nested lists and maps, so a flat list costs one look per element.
fn check_value_nesting<'a>(
    items: impl Iterator<Item = &'a RuntimeValue>,
    span: SourceSpan,
) -> Result<(), EvalError> {
    let nested =
        |value: &&RuntimeValue| matches!(value, RuntimeValue::List(_) | RuntimeValue::Map(_));
    let mut stack: Vec<(&RuntimeValue, usize)> = items.filter(nested).map(|v| (v, 2)).collect();
    while let Some((value, level)) = stack.pop() {
        if level > MAX_VALUE_NESTING {
            return Err(EvalError::new(
                format!(
                    "a list or map nests more than {MAX_VALUE_NESTING} levels of lists and maps"
                ),
                span,
            ));
        }
        match value {
            RuntimeValue::List(items) => {
                stack.extend(items.iter().filter(nested).map(|v| (v, level + 1)))
            }
            RuntimeValue::Map(entries) => {
                stack.extend(entries.values().filter(nested).map(|v| (v, level + 1)))
            }
            _ => {}
        }
    }
    Ok(())
}

/// A function name in ASCII lowercase, as [`call_scalar_function`] matches
/// it. A one-segment name of at most [`LowercaseName::INLINE`] bytes is
/// borrowed when already lowercase and lowercased into an inline buffer
/// otherwise; only a longer or dotted name (`apoc.text.join`) is built on
/// the heap, as before (`joined().to_ascii_lowercase()` cost three
/// allocations per call, which made every row of a statement calling
/// `toString` or `size` pay six allocations and frees).
struct LowercaseName {
    buf: [u8; LowercaseName::INLINE],
    owned: String,
}

impl Default for LowercaseName {
    #[inline]
    fn default() -> Self {
        LowercaseName {
            buf: [0; LowercaseName::INLINE],
            owned: String::new(),
        }
    }
}

impl LowercaseName {
    const INLINE: usize = 48;

    #[inline]
    fn of<'a>(&'a mut self, name: &'a crate::parser::ast::QualifiedName) -> &'a str {
        if let [single] = name.segments.as_slice() {
            let text = single.name.as_str();
            if !text.bytes().any(|b| b.is_ascii_uppercase()) {
                return text;
            }
            if text.len() <= Self::INLINE {
                let out = &mut self.buf[..text.len()];
                out.copy_from_slice(text.as_bytes());
                out.make_ascii_lowercase();
                // ASCII lowercasing keeps valid UTF-8 valid.
                if let Ok(lowered) = std::str::from_utf8(out) {
                    return lowered;
                }
            }
        }
        self.owned = name.joined().to_ascii_lowercase();
        &self.owned
    }
}

/// `btrim(s, chars)`: `s` without the leading and trailing characters found
/// in `chars`. Linear in `|s| + |chars|` whatever they hold (rQ911-1: a scan
/// of `chars` per character of `s` made 30 KB of each take 175 ms when every
/// character of `s` was in `chars` near its end), without paying for a set
/// on every call: like 3.7, the characters looked at are first found by a
/// scan of `chars`, and only once those scans have read about 4 KiB of
/// `chars` is a set built (a stack bitmap for an ASCII set).
fn btrim_chars<'a>(s: &'a str, chars: &str) -> &'a str {
    if chars.len() <= 16 {
        return s.trim_matches(|c| chars.contains(c));
    }
    /// Bytes of `chars` scanned before the set is built.
    const SCAN_BUDGET_BYTES: usize = 4096;
    enum CharSet {
        Ascii(u128),
        Any(std::collections::HashSet<char>),
    }
    impl CharSet {
        fn new(chars: &str) -> Self {
            if chars.is_ascii() {
                CharSet::Ascii(chars.bytes().fold(0u128, |bits, b| bits | (1u128 << b)))
            } else {
                CharSet::Any(chars.chars().collect())
            }
        }
        fn contains(&self, c: char) -> bool {
            match self {
                CharSet::Ascii(bits) => (c as u32) < 128 && bits & (1u128 << (c as u32)) != 0,
                CharSet::Any(set) => set.contains(&c),
            }
        }
    }
    let mut scans_left = (SCAN_BUDGET_BYTES / chars.len()).max(2);
    let mut set: Option<CharSet> = None;
    s.trim_matches(|c: char| {
        if let Some(set) = &set {
            return set.contains(c);
        }
        if scans_left > 0 {
            scans_left -= 1;
            return chars.contains(c);
        }
        let built = CharSet::new(chars);
        let found = built.contains(c);
        set = Some(built);
        found
    })
}

/// Microseconds since the Unix epoch, read from the wall clock. Shared by the
/// zero-argument `datetime()` / `date()` constructors.
fn now_micros() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0)
}

/// Parse an ISO-8601 / RFC3339 datetime into microseconds since the epoch.
/// Accepts an offset-qualified RFC3339 string, a bare `YYYY-MM-DDTHH:MM:SS`
/// (interpreted as UTC), and a bare `YYYY-MM-DD` (promoted to midnight UTC).
fn parse_iso_datetime(s: &str, span: SourceSpan) -> Result<RuntimeValue, EvalError> {
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(s) {
        return Ok(RuntimeValue::DateTime(
            dt.with_timezone(&chrono::Utc).timestamp_micros(),
        ));
    }
    for fmt in ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"] {
        if let Ok(ndt) = chrono::NaiveDateTime::parse_from_str(s, fmt) {
            return Ok(RuntimeValue::DateTime(ndt.and_utc().timestamp_micros()));
        }
    }
    if let Ok(d) = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        let ndt = d.and_hms_opt(0, 0, 0).expect("midnight is always valid");
        return Ok(RuntimeValue::DateTime(ndt.and_utc().timestamp_micros()));
    }
    Err(EvalError::new(
        format!("datetime(): could not parse `{s}` as an ISO-8601 datetime"),
        span,
    ))
}

/// Parse a `YYYY-MM-DD` string into days since the epoch.
fn parse_iso_date(s: &str, span: SourceSpan) -> Result<RuntimeValue, EvalError> {
    match chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        Ok(d) => {
            let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).expect("epoch is valid");
            Ok(RuntimeValue::Date(
                d.signed_duration_since(epoch).num_days() as i32,
            ))
        }
        Err(_) => Err(EvalError::new(
            format!("date(): could not parse `{s}` as YYYY-MM-DD"),
            span,
        )),
    }
}

fn single_arg<'a>(
    name: &str,
    args: &[&'a RuntimeValue],
    span: SourceSpan,
) -> Result<&'a RuntimeValue, EvalError> {
    match args {
        [single] => Ok(single),
        _ => Err(EvalError::new(
            format!("`{}` expects exactly 1 argument", name),
            span,
        )),
    }
}

/// Coerce a builtin argument that must be an integer. `Null` yields
/// `Ok(None)` so the caller can propagate Null; a non-integer is an error.
fn want_int(v: &RuntimeValue, fname: &str, span: SourceSpan) -> Result<Option<i64>, EvalError> {
    match v {
        RuntimeValue::Null => Ok(None),
        RuntimeValue::Integer(n) => Ok(Some(*n)),
        other => Err(EvalError::new(
            format!("{} expects an integer, got {}", fname, other.type_name()),
            span,
        )),
    }
}

/// Apply a float transform, promoting an Integer first; non-numbers -> Null.
/// Owned copies of borrowed call arguments, for the 3.6 value-function
/// modules (temporal, spatial, math) whose entry points take `&[RuntimeValue]`.
fn owned_args(args: &[&RuntimeValue]) -> Vec<RuntimeValue> {
    args.iter().map(|v| (*v).clone()).collect()
}

fn num_to_float(v: &RuntimeValue, f: impl Fn(f64) -> f64) -> RuntimeValue {
    match v {
        RuntimeValue::Integer(n) => RuntimeValue::Float(f(*n as f64)),
        RuntimeValue::Float(x) => RuntimeValue::Float(f(*x)),
        _ => RuntimeValue::Null,
    }
}

/// Sum of products in f64. Embeddings are stored as f32; accumulating in f64
/// keeps the dot product (and the norms derived from it) numerically stable
/// over high-dimensional vectors.
fn vec_dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
}

/// Score a candidate vector against a query for the `VectorSearch` flat
/// fallback (RFC-030). Mirrors the `cosine_similarity` / `dot_product` /
/// `euclidean_distance` builtins but returns the value the score column should
/// hold **plus** `true` when higher-is-better (cosine/dot similarity) so the
/// caller can rank correctly. `None` ⇒ drop the candidate (NULL operand, or a
/// zero-magnitude vector making cosine undefined). A dimension mismatch is a
/// usage error.
pub(crate) fn vector_score(
    distance: crate::plan::logical::VectorDistance,
    a: &RuntimeValue,
    b: &RuntimeValue,
    span: SourceSpan,
) -> Result<Option<(f64, bool)>, EvalError> {
    use crate::plan::logical::VectorDistance;
    let Some(av) = coerce_vector(a, "vector", span)? else {
        return Ok(None);
    };
    let Some(bv) = coerce_vector(b, "vector", span)? else {
        return Ok(None);
    };
    if av.len() != bv.len() {
        return Err(EvalError::new(
            format!("vector dimension mismatch ({} vs {})", av.len(), bv.len()),
            span,
        ));
    }
    Ok(Some(match distance {
        VectorDistance::Dot => (vec_dot_f64(&av, &bv), true),
        VectorDistance::Euclidean => {
            let sum: f64 = av
                .iter()
                .zip(&bv)
                .map(|(x, y)| {
                    let d = *x as f64 - *y as f64;
                    d * d
                })
                .sum();
            (sum.sqrt(), false)
        }
        VectorDistance::Cosine => {
            let na = vec_dot_f64(&av, &av).sqrt();
            let nb = vec_dot_f64(&bv, &bv).sqrt();
            // Zero magnitude ⇒ cosine undefined ⇒ drop (mirrors the
            // `cosine_similarity` builtin's NULL and the index build's all-zero
            // skip; the `try_index_search` zero-query guard keeps the index path
            // in agreement). Dot/L2 above stay defined on a zero operand.
            if na == 0.0 || nb == 0.0 {
                return Ok(None);
            }
            (vec_dot_f64(&av, &bv) / (na * nb), true)
        }
    }))
}

/// Coerce a similarity/distance operand into a vector. Accepts a stored
/// `Vector` or a numeric `List` (so a `$param` array works without an explicit
/// `vector()` wrap). `Null` yields `Ok(None)` so the caller can propagate NULL;
/// a non-numeric element or a non-vector value is an error.
fn coerce_vector(
    v: &RuntimeValue,
    fname: &str,
    span: SourceSpan,
) -> Result<Option<Vec<f32>>, EvalError> {
    match v {
        RuntimeValue::Null => Ok(None),
        RuntimeValue::Vector(items) => Ok(Some(items.clone())),
        // Asymmetric scoring: a stored int8 vector dequantizes to f32 here, so a
        // similarity against an f32 query (or another vector) is computed in f32
        // with f64 accumulation. `code * scale` recovers the approximation the
        // recall harness measured (RFC int8 quantization).
        RuntimeValue::Vector8 { codes, scale } => {
            Ok(Some(codes.iter().map(|&c| c as f32 * *scale).collect()))
        }
        RuntimeValue::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (idx, it) in items.iter().enumerate() {
                match it {
                    RuntimeValue::Float(f) => out.push(*f as f32),
                    RuntimeValue::Integer(n) => out.push(*n as f32),
                    other => {
                        return Err(EvalError::new(
                            format!(
                                "{}: vector elements must be numeric; got {} at index {}",
                                fname,
                                other.type_name(),
                                idx
                            ),
                            span,
                        ));
                    }
                }
            }
            Ok(Some(out))
        }
        other => Err(EvalError::new(
            format!("{} requires vectors; got {}", fname, other.type_name()),
            span,
        )),
    }
}

/// A coerced pair of equal-length vector operands, or `None` when either
/// operand was NULL (so the caller propagates NULL).
type VectorPair = Option<(Vec<f32>, Vec<f32>)>;

/// Pull the two operands of a vector similarity/distance builtin, returning
/// `Ok(None)` when either is NULL so the caller yields NULL. Errors on arity, a
/// non-vector operand, or a dimension mismatch.
fn vector_pair(
    name: &str,
    args: &[&RuntimeValue],
    span: SourceSpan,
) -> Result<VectorPair, EvalError> {
    let (a, b) = match args {
        [a, b] => (a, b),
        _ => {
            return Err(EvalError::new(
                format!("`{}` expects exactly 2 vectors", name),
                span,
            ))
        }
    };
    let va = match coerce_vector(a, name, span)? {
        Some(v) => v,
        None => return Ok(None),
    };
    let vb = match coerce_vector(b, name, span)? {
        Some(v) => v,
        None => return Ok(None),
    };
    if va.len() != vb.len() {
        return Err(EvalError::new(
            format!(
                "{}: vectors must have the same dimension ({} vs {})",
                name,
                va.len(),
                vb.len()
            ),
            span,
        ));
    }
    Ok(Some((va, vb)))
}

/// `left(s, n)` / `right(s, n)`: the first / last `n` characters.
fn str_left_right(
    args: &[&RuntimeValue],
    span: SourceSpan,
    left: bool,
) -> Result<RuntimeValue, EvalError> {
    let fname = if left {
        "left(string, length)"
    } else {
        "right(string, length)"
    };
    let (s, n) = match args {
        [RuntimeValue::String(s), n] => (s, n),
        [RuntimeValue::Null, _] => return Ok(RuntimeValue::Null),
        _ => {
            return Err(EvalError::new(
                format!("{} expects a string and an integer", fname),
                span,
            ))
        }
    };
    let n = match want_int(n, fname, span)? {
        Some(n) => n,
        None => return Ok(RuntimeValue::Null),
    };
    if n < 0 {
        return Err(EvalError::new(
            format!("{}: length must be non-negative", fname),
            span,
        ));
    }
    let chars: Vec<char> = s.chars().collect();
    let n = (n as usize).min(chars.len());
    let out: String = if left {
        chars[..n].iter().collect()
    } else {
        chars[chars.len() - n..].iter().collect()
    };
    Ok(RuntimeValue::String(out))
}

/// `substring(s, start[, length])`: 0-based, by character (Neo4j semantics).
fn str_substring(args: &[&RuntimeValue], span: SourceSpan) -> Result<RuntimeValue, EvalError> {
    let fname = "substring(string, start[, length])";
    let (s, start, len) = match args {
        [RuntimeValue::String(s), start] => (s, start, None),
        [RuntimeValue::String(s), start, len] => (s, start, Some(len)),
        [RuntimeValue::Null, ..] => return Ok(RuntimeValue::Null),
        _ => {
            return Err(EvalError::new(
                format!("{} expects a string and integer offsets", fname),
                span,
            ))
        }
    };
    let start = match want_int(start, fname, span)? {
        Some(n) => n,
        None => return Ok(RuntimeValue::Null),
    };
    if start < 0 {
        return Err(EvalError::new(
            format!("{}: start must be non-negative", fname),
            span,
        ));
    }
    let chars: Vec<char> = s.chars().collect();
    let start = (start as usize).min(chars.len());
    let end = match len {
        None => chars.len(),
        Some(l) => {
            let l = match want_int(l, fname, span)? {
                Some(l) => l,
                None => return Ok(RuntimeValue::Null),
            };
            if l < 0 {
                return Err(EvalError::new(
                    format!("{}: length must be non-negative", fname),
                    span,
                ));
            }
            start.saturating_add(l as usize).min(chars.len())
        }
    };
    Ok(RuntimeValue::String(chars[start..end].iter().collect()))
}

/// `replace(s, search, replacement)`: replace every occurrence.
fn str_replace(args: &[&RuntimeValue], span: SourceSpan) -> Result<RuntimeValue, EvalError> {
    match args {
        [RuntimeValue::String(s), RuntimeValue::String(search), RuntimeValue::String(rep)] => {
            Ok(RuntimeValue::String(s.replace(search.as_str(), rep)))
        }
        [RuntimeValue::Null, _, _] | [_, RuntimeValue::Null, _] | [_, _, RuntimeValue::Null] => {
            Ok(RuntimeValue::Null)
        }
        _ => Err(EvalError::new(
            "replace(string, search, replacement) expects three strings",
            span,
        )),
    }
}

/// `split(s, delimiter)`: an empty delimiter splits into characters.
fn str_split(args: &[&RuntimeValue], span: SourceSpan) -> Result<RuntimeValue, EvalError> {
    match args {
        [RuntimeValue::String(s), RuntimeValue::String(delim)] => {
            let parts: Vec<RuntimeValue> = if delim.is_empty() {
                s.chars()
                    .map(|c| RuntimeValue::String(c.to_string()))
                    .collect()
            } else {
                s.split(delim.as_str())
                    .map(|p| RuntimeValue::String(p.to_string()))
                    .collect()
            };
            Ok(RuntimeValue::List(parts))
        }
        [RuntimeValue::Null, _] | [_, RuntimeValue::Null] => Ok(RuntimeValue::Null),
        _ => Err(EvalError::new(
            "split(string, delimiter) expects two strings",
            span,
        )),
    }
}

/// `range(start, end[, step])`: an inclusive integer list (Neo4j semantics).
/// `normalize(s [, form])`: the Unicode normal form of `s`, NFC unless the
/// second argument names `NFD`, `NFKC` or `NFKD` (the parser turns the bare
/// keyword into a string). Null in, null out.
fn normalize_fn(args: &[&RuntimeValue], span: SourceSpan) -> Result<RuntimeValue, EvalError> {
    use unicode_normalization::UnicodeNormalization as _;
    let form = match args.get(1) {
        None => "NFC".to_string(),
        Some(RuntimeValue::String(form)) => form.to_ascii_uppercase(),
        Some(RuntimeValue::Null) => return Ok(RuntimeValue::Null),
        Some(other) => {
            return Err(EvalError::new(
                format!(
                    "normalize() expects a normal form (NFC, NFD, NFKC or NFKD), got {}",
                    other.type_name()
                ),
                span,
            ))
        }
    };
    let s = match args[0] {
        RuntimeValue::String(s) => s,
        RuntimeValue::Null => return Ok(RuntimeValue::Null),
        other => {
            return Err(EvalError::new(
                format!("normalize() expects a string, got {}", other.type_name()),
                span,
            ))
        }
    };
    Ok(RuntimeValue::String(match form.as_str() {
        "NFC" => s.nfc().collect(),
        "NFD" => s.nfd().collect(),
        "NFKC" => s.nfkc().collect(),
        "NFKD" => s.nfkd().collect(),
        _ => {
            return Err(EvalError::new(
                format!("normalize(): unknown normal form `{form}` (NFC, NFD, NFKC or NFKD)"),
                span,
            ))
        }
    }))
}

fn range_fn(args: &[&RuntimeValue], span: SourceSpan) -> Result<RuntimeValue, EvalError> {
    let (start, end, step) = match args {
        [a, b] => (a, b, None),
        [a, b, c] => (a, b, Some(c)),
        _ => {
            return Err(EvalError::new(
                "range(start, end[, step]) expects two or three integers",
                span,
            ))
        }
    };
    let (start, end) = match (
        want_int(start, "range()", span)?,
        want_int(end, "range()", span)?,
    ) {
        (Some(s), Some(e)) => (s, e),
        _ => return Ok(RuntimeValue::Null),
    };
    let step = match step {
        None => 1,
        Some(v) => match want_int(v, "range()", span)? {
            Some(s) => s,
            None => return Ok(RuntimeValue::Null),
        },
    };
    if step == 0 {
        return Err(EvalError::new("range(): step must be non-zero", span));
    }
    // Deterministic materialization guard (field report 3 follow-up, item
    // 60): `range()` allocates its whole list before any operator-level
    // check can run, so a single `UNWIND range(1, huge)` used to OOM the
    // process before the row cap fired. When a cap is in scope, a range
    // longer than the cap is rejected BEFORE it allocates — such a list
    // could never be unwound legally anyway, and the cap's contract is a
    // bound on what one statement may materialise.
    if let Some(cap) = crate::exec::limits::scoped_row_cap() {
        let distance = i128::from(end) - i128::from(start);
        let steps = distance / i128::from(step);
        // Opposite-direction ranges are empty; same-direction ones hold
        // `steps + 1` items.
        let len: u128 = if steps < 0 { 0 } else { steps as u128 + 1 };
        if len > cap as u128 {
            return Err(EvalError::new(
                format!(
                    "range() of {len} items exceeds the configured row cap of {cap}; \
                     use a smaller range or batch the work"
                ),
                span,
            ));
        }
    }
    // The same reasoning applies to the working-memory budget (#203): check
    // the list's slots before allocating them. A growing `Vec` can hold up
    // to twice its length while it doubles, so charge that.
    if crate::exec::memory::memory_scoped() {
        let distance = i128::from(end) - i128::from(start);
        let steps = distance / i128::from(step);
        let len: u128 = if steps < 0 { 0 } else { steps as u128 + 1 };
        let slots = len.saturating_mul(2 * std::mem::size_of::<RuntimeValue>() as u128);
        let bytes = usize::try_from(slots).unwrap_or(usize::MAX);
        if let Err(crate::exec::walker::ExecError::MemoryLimit(exceeded)) =
            crate::exec::memory::check_transient(bytes)
        {
            return Err(EvalError {
                message: format!("range() of {len} items: {exceeded}"),
                span,
                kind: EvalErrorKind::MemoryLimit(exceeded),
            });
        }
    }
    let mut out = Vec::new();
    let mut i = start;
    loop {
        if (step > 0 && i > end) || (step < 0 && i < end) {
            break;
        }
        probe_interrupt(out.len(), span)?;
        out.push(RuntimeValue::Integer(i));
        match i.checked_add(step) {
            Some(next) => i = next,
            None => break,
        }
    }
    Ok(RuntimeValue::List(out))
}

/// Amortised deadline / cancel probe for per-element expression loops
/// (`range()`, `reduce`, list comprehensions, quantifiers): checks the guards
/// on every [`CHECK_STRIDE`](namidb_storage::cancel::CHECK_STRIDE)-th
/// element. Each element of the binding loops clones the row, so a
/// million-element `reduce` used to outlive the query timeout.
#[inline]
fn probe_interrupt(index: usize, span: SourceSpan) -> Result<(), EvalError> {
    if !index.is_multiple_of(namidb_storage::cancel::CHECK_STRIDE) {
        return Ok(());
    }
    match namidb_storage::cancel::interrupted() {
        None => Ok(()),
        Some(namidb_storage::cancel::Interrupt::Timeout) => {
            Err(EvalError::interrupted(EvalErrorKind::Timeout, span))
        }
        Some(namidb_storage::cancel::Interrupt::Cancelled) => {
            Err(EvalError::interrupted(EvalErrorKind::Cancelled, span))
        }
        Some(namidb_storage::cancel::Interrupt::MemoryLimit) => {
            match crate::exec::memory::scoped_memory_error() {
                crate::exec::walker::ExecError::MemoryLimit(exceeded) => Err(
                    EvalError::interrupted(EvalErrorKind::MemoryLimit(exceeded), span),
                ),
                _ => Err(EvalError::interrupted(EvalErrorKind::Cancelled, span)),
            }
        }
    }
}

/// Evaluate `reduce(acc = init, x IN list | expr)`: fold `list` into a
/// single value, rebinding `acc` to the body's result per element.
fn eval_reduce(
    r: &crate::parser::ast::Reduce,
    row: &Row,
    params: &Params,
) -> Result<RuntimeValue, EvalError> {
    let list_v = evaluate_ref(&r.list, row, params)?;
    match list_v.as_ref() {
        RuntimeValue::List(_) => {}
        RuntimeValue::Null => return Ok(RuntimeValue::Null),
        other => {
            return Err(EvalError::new(
                format!("reduce() requires a list, got {}", other.type_name()),
                r.list.span,
            ));
        }
    }
    let mut acc = evaluate(&r.init, row, params)?;
    let pipeline = crate::exec::pipeline::row_pipeline_enabled();
    // One scope for every element: copying the row per element copied the
    // list too when the row binds it (`WITH range(..) AS xs`), quadratic in
    // its length. Each step overwrites the accumulator and the variable.
    // The scope holds only the bindings the body reads (3.6).
    let mut local = loop_scope(row, &[&r.expression], pipeline);
    // `reduce(acc = [], x IN xs | acc + [x])` builds a list: append to the
    // accumulator in place instead of copying it on every step (quadratic).
    let in_place = pipeline.then(|| reduce_append_operand(r)).flatten();
    if in_place.is_some() {
        namidb_storage::row_route::record_row(namidb_storage::row_route::RowRoute::ReduceInPlace);
    }
    let mut step = |index: usize, item: RuntimeValue, acc: RuntimeValue| {
        probe_interrupt(index, r.list.span)?;
        local.set(r.variable.name.clone(), item);
        match in_place {
            Some(rhs) => {
                // `rhs` never reads the accumulator, so it is not bound.
                let rhs_v = evaluate(rhs, &local, params)?;
                append_in_place(acc, rhs_v, r.expression.span)
            }
            None => {
                local.set(r.accumulator.name.clone(), acc);
                evaluate(&r.expression, &local, params)
            }
        }
    };
    match list_v {
        Cow::Owned(RuntimeValue::List(items)) => {
            for (index, item) in items.into_iter().enumerate() {
                acc = step(index, item, acc)?;
            }
        }
        Cow::Borrowed(RuntimeValue::List(items)) => {
            for (index, item) in items.iter().enumerate() {
                acc = step(index, item.clone(), acc)?;
            }
        }
        _ => unreachable!("checked to be a list above"),
    }
    Ok(acc)
}

/// The right operand of a `reduce` body of the form `acc + rhs` where `rhs`
/// never reads `acc`: the body can then extend the accumulator in place.
fn reduce_append_operand(r: &crate::parser::ast::Reduce) -> Option<&Expression> {
    let ExpressionKind::Binary {
        op: BinaryOp::Add,
        left,
        right,
    } = &r.expression.kind
    else {
        return None;
    };
    let ExpressionKind::Variable(var) = &left.kind else {
        return None;
    };
    if var.name != r.accumulator.name {
        return None;
    }
    let mut names = Vec::new();
    if !collect_free_names(right, &mut names) || names.contains(&r.accumulator.name.as_str()) {
        return None;
    }
    Some(right)
}

/// `acc + rhs` with the accumulator consumed: identical to
/// `eval_binary(Add, acc, rhs)`, but a list (or string) accumulator grows in
/// place instead of being copied.
fn append_in_place(
    acc: RuntimeValue,
    rhs: RuntimeValue,
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    match (acc, rhs) {
        (RuntimeValue::Null, _) | (_, RuntimeValue::Null) => Ok(RuntimeValue::Null),
        (RuntimeValue::List(mut xs), RuntimeValue::List(ys)) => {
            xs.extend(ys);
            Ok(RuntimeValue::List(xs))
        }
        (RuntimeValue::List(mut xs), y) => {
            xs.push(y);
            Ok(RuntimeValue::List(xs))
        }
        (RuntimeValue::String(mut x), RuntimeValue::String(y)) => {
            x.push_str(&y);
            Ok(RuntimeValue::String(x))
        }
        (acc, rhs) => eval_binary(BinaryOp::Add, &acc, &rhs, span),
    }
}

/// The scope a list loop evaluates its body in: the row restricted to the
/// bindings the body may read (3.6), so a row that also carries a large list
/// or node is not copied once per call. The whole row when the body contains
/// a form whose reads are not visible here, or with the pipeline off.
fn loop_scope(row: &Row, body: &[&Expression], pipeline: bool) -> Row {
    if !pipeline {
        return row.clone();
    }
    let mut names = Vec::new();
    if !body.iter().all(|expr| collect_free_names(expr, &mut names)) {
        return row.clone();
    }
    let mut local = Row::new();
    for name in names {
        if let Some(value) = row.get(name) {
            if !local.bindings.contains_key(name) {
                local.set(name.to_string(), value.clone());
            }
        }
    }
    if local.bindings.len() < row.bindings.len() {
        namidb_storage::row_route::record_row(namidb_storage::row_route::RowRoute::LoopScopePruned);
    }
    local
}

/// Append every binding name `expr` may read to `out` (over-collecting
/// loop-local names is harmless). `false` when `expr` holds a form whose
/// reads live in a sub-plan (EXISTS, pattern comprehension) or `*`: the
/// caller must then keep the whole row.
pub(crate) fn collect_free_names<'e>(expr: &'e Expression, out: &mut Vec<&'e str>) -> bool {
    match &expr.kind {
        ExpressionKind::Variable(ident) => {
            out.push(ident.name.as_str());
            true
        }
        ExpressionKind::Literal(_) | ExpressionKind::Parameter(_) => true,
        ExpressionKind::Property(pa) => collect_free_names(&pa.target, out),
        ExpressionKind::Index { target, index } => {
            collect_free_names(target, out) && collect_free_names(index, out)
        }
        ExpressionKind::Range { target, from, to } => {
            collect_free_names(target, out)
                && from.as_deref().is_none_or(|e| collect_free_names(e, out))
                && to.as_deref().is_none_or(|e| collect_free_names(e, out))
        }
        ExpressionKind::Unary { expr, .. } | ExpressionKind::IsNull { expr, .. } => {
            collect_free_names(expr, out)
        }
        ExpressionKind::Binary { left, right, .. } => {
            collect_free_names(left, out) && collect_free_names(right, out)
        }
        ExpressionKind::In { item, list } => {
            collect_free_names(item, out) && collect_free_names(list, out)
        }
        ExpressionKind::StringTest {
            target, pattern, ..
        } => collect_free_names(target, out) && collect_free_names(pattern, out),
        ExpressionKind::FunctionCall { args, .. } => {
            args.iter().all(|arg| collect_free_names(arg, out))
        }
        ExpressionKind::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            scrutinee
                .as_deref()
                .is_none_or(|e| collect_free_names(e, out))
                && branches
                    .iter()
                    .all(|b| collect_free_names(&b.when, out) && collect_free_names(&b.then, out))
                && otherwise
                    .as_deref()
                    .is_none_or(|e| collect_free_names(e, out))
        }
        ExpressionKind::List(items) => items.iter().all(|e| collect_free_names(e, out)),
        ExpressionKind::Map(map) => map.entries.iter().all(|(_, v)| collect_free_names(v, out)),
        ExpressionKind::Reduce(r) => {
            collect_free_names(&r.init, out)
                && collect_free_names(&r.list, out)
                && collect_free_names(&r.expression, out)
        }
        ExpressionKind::Quantifier(q) => {
            collect_free_names(&q.list, out) && collect_free_names(&q.predicate, out)
        }
        ExpressionKind::ListComprehension(lc) => {
            collect_free_names(&lc.list, out)
                && lc
                    .predicate
                    .as_ref()
                    .is_none_or(|p| collect_free_names(p, out))
                && lc
                    .projection
                    .as_ref()
                    .is_none_or(|p| collect_free_names(p, out))
        }
        ExpressionKind::Exists(_)
        | ExpressionKind::ExistsSubquery(_)
        | ExpressionKind::Subquery(_)
        | ExpressionKind::PatternComprehension(_)
        | ExpressionKind::Star => false,
    }
}

fn eval_list_comprehension(
    lc: &crate::parser::ListComprehension,
    row: &Row,
    params: &Params,
) -> Result<RuntimeValue, EvalError> {
    let list_v = evaluate(&lc.list, row, params)?;
    let items = match list_v {
        RuntimeValue::List(items) => items,
        RuntimeValue::Null => return Ok(RuntimeValue::Null),
        other => {
            return Err(EvalError::new(
                format!(
                    "list comprehension requires a list, got {}",
                    other.type_name()
                ),
                lc.list.span,
            ));
        }
    };
    let pipeline = crate::exec::pipeline::row_pipeline_enabled();
    let mut out = Vec::with_capacity(items.len());
    // One scope for every element (see `eval_reduce`).
    let body: Vec<&Expression> = lc.predicate.iter().chain(lc.projection.iter()).collect();
    let mut local = loop_scope(row, &body, pipeline);
    for (index, item) in items.into_iter().enumerate() {
        probe_interrupt(index, lc.list.span)?;
        if pipeline && lc.projection.is_none() {
            // Move the element into the scope and take it back: no copy.
            local.set(lc.variable.name.clone(), item);
            if let Some(pred) = &lc.predicate {
                let v = evaluate(pred, &local, params)?;
                if v.as_bool() != Some(true) {
                    continue;
                }
            }
            let item = local
                .bindings
                .remove(&lc.variable.name)
                .unwrap_or(RuntimeValue::Null);
            out.push(item);
            continue;
        }
        local.set(lc.variable.name.clone(), item.clone());
        if let Some(pred) = &lc.predicate {
            let v = evaluate(pred, &local, params)?;
            if v.as_bool() != Some(true) {
                continue;
            }
        }
        let projected = match &lc.projection {
            Some(p) => evaluate(p, &local, params)?,
            None => item,
        };
        out.push(projected);
    }
    Ok(RuntimeValue::List(out))
}

/// Evaluate a list quantifier `all|any|none|single(x IN list WHERE pred)`.
/// Binds `x` over each element and aggregates the boolean predicate with
/// three-valued logic: a NULL predicate result is neither true nor false, so an
/// otherwise-decided quantifier returns NULL rather than a wrong boolean.
fn eval_quantifier(
    q: &crate::parser::Quantifier,
    row: &Row,
    params: &Params,
) -> Result<RuntimeValue, EvalError> {
    use crate::parser::QuantifierKind;
    let items = match evaluate(&q.list, row, params)? {
        RuntimeValue::List(items) => items,
        RuntimeValue::Null => return Ok(RuntimeValue::Null),
        other => {
            return Err(EvalError::new(
                format!("list quantifier requires a list, got {}", other.type_name()),
                q.list.span,
            ));
        }
    };

    let mut true_count = 0usize;
    let mut any_null = false;
    // One scope for every element (see `eval_reduce`).
    let mut local = loop_scope(
        row,
        &[&q.predicate],
        crate::exec::pipeline::row_pipeline_enabled(),
    );
    for (index, item) in items.into_iter().enumerate() {
        probe_interrupt(index, q.list.span)?;
        local.set(q.variable.name.clone(), item);
        match evaluate(&q.predicate, &local, params)?.as_bool() {
            Some(true) => {
                true_count += 1;
                match q.kind {
                    // Decisive early exits (independent of the remaining
                    // elements, so NULLs after this point cannot change them).
                    QuantifierKind::Any => return Ok(RuntimeValue::Bool(true)),
                    QuantifierKind::None => return Ok(RuntimeValue::Bool(false)),
                    QuantifierKind::Single if true_count > 1 => {
                        return Ok(RuntimeValue::Bool(false));
                    }
                    _ => {}
                }
            }
            Some(false) => {
                if q.kind == QuantifierKind::All {
                    return Ok(RuntimeValue::Bool(false));
                }
            }
            None => any_null = true,
        }
    }

    let result = match q.kind {
        // No decisive element seen; a NULL leaves the answer unknown.
        QuantifierKind::All | QuantifierKind::None => {
            if any_null {
                return Ok(RuntimeValue::Null);
            }
            true
        }
        QuantifierKind::Any => {
            if any_null {
                return Ok(RuntimeValue::Null);
            }
            false
        }
        // Exactly one true is only known when no element was null.
        QuantifierKind::Single => {
            if any_null {
                return Ok(RuntimeValue::Null);
            }
            true_count == 1
        }
    };
    Ok(RuntimeValue::Bool(result))
}

#[cfg(test)]
mod tests {
    use super::super::value::NodeValue;
    use super::*;
    use crate::parser::parse;

    /// A function name is matched lowercased; the inline and borrowed
    /// forms give the same text the heap-built one did.
    #[test]
    fn lowercase_name_matches_the_joined_lowercase() {
        use crate::parser::ast::{Identifier, QualifiedName};
        let span = crate::parser::SourceSpan::new(0, 0);
        let long = "A".repeat(LowercaseName::INLINE + 1);
        let names: Vec<QualifiedName> = [
            "size",
            "toString",
            "TOUPPER",
            "Größe",
            "x".repeat(LowercaseName::INLINE).as_str(),
            long.as_str(),
        ]
        .iter()
        .map(|n| QualifiedName::single(Identifier::new(*n, span)))
        .chain(std::iter::once(QualifiedName {
            segments: vec![
                Identifier::new("Apoc", span),
                Identifier::new("text", span),
                Identifier::new("Join", span),
            ],
            span,
        }))
        .collect();
        for name in &names {
            let mut lowered = LowercaseName::default();
            assert_eq!(lowered.of(name), name.joined().to_ascii_lowercase());
        }
    }

    /// rQ911-1: `btrim` with a character set answers as before, with a
    /// short set (scanned) and a long one (hashed), and a 30 KB string
    /// whose every character is in a 30 KB set no longer costs
    /// `|s| x |chars|` (175 ms before; generous bound for a loaded box).
    #[test]
    fn btrim_with_a_character_set_follows_the_size_of_its_arguments() {
        assert_eq!(btrim_chars("xxaxx", "x"), "a");
        assert_eq!(btrim_chars("--a-b--", "-"), "a-b");
        assert_eq!(btrim_chars("aaa", "a"), "");
        let long_set: String = ('a'..='z').chain('A'..='Z').collect();
        assert_eq!(btrim_chars("abc123xyz", &long_set), "123");
        assert_eq!(btrim_chars("ßaß", "ßxyzxyzxyzxyzxyzxyz"), "a");
        // Long trims pass from the scan to the set (ASCII bitmap, or a hash
        // set for other characters) and answer the same as a plain scan.
        for set in [
            long_set.clone(),
            format!("{long_set}ßé€"),
            format!("é{long_set}"),
        ] {
            for edge in ["ab", "Zz", "", "aé€ß"] {
                let s = format!("{}1-2{}", edge.repeat(3_000), edge.repeat(2_000));
                let want = s.trim_matches(|c| set.contains(c));
                assert_eq!(btrim_chars(&s, &set), want, "set {set:?} edge {edge:?}");
            }
        }
        // The highest ASCII character, past the scan into the bitmap.
        let s = format!("{}1{}", "\u{7f}".repeat(200), "\u{7f}".repeat(200));
        assert_eq!(btrim_chars(&s, &format!("{long_set}\u{7f}")), "1");
        // A 30,000-character set over a 30,000-character string: a plain
        // scan per character is 9e8 comparisons a run. Measured against
        // the same trims with a one-character set on this machine and load
        // (the quadratic path is about 30,000 times that), not a fixed time.
        let s = "a".repeat(30_000);
        let chars = format!("{}a", "b".repeat(29_999));
        let control = {
            let started = std::time::Instant::now();
            for _ in 0..10 {
                assert_eq!(btrim_chars(&s, "a"), "");
            }
            started.elapsed()
        };
        let started = std::time::Instant::now();
        for _ in 0..10 {
            assert_eq!(btrim_chars(&s, &chars), "");
        }
        let took = started.elapsed();
        assert!(
            took < std::time::Duration::from_millis(500).max(control * 100),
            "10 runs took {took:?}, the one-character control {control:?}"
        );
    }

    /// A list or map literal refuses to nest past [`MAX_VALUE_NESTING`]
    /// levels with a statement error, and builds a value exactly that deep.
    #[test]
    fn list_and_map_literals_refuse_to_nest_past_the_limit() {
        std::thread::Builder::new()
            .stack_size(256 * 1024 * 1024)
            .spawn(|| {
                let nested = |levels: usize| {
                    let mut value = RuntimeValue::List(Vec::new());
                    for _ in 1..levels {
                        value = RuntimeValue::List(vec![value]);
                    }
                    value
                };
                let eval = |query: &str, v: RuntimeValue| {
                    let parsed = parse(&format!("RETURN {query} AS x")).unwrap();
                    let crate::parser::Clause::Return(ret) = &parsed.head.clauses[0] else {
                        panic!("RETURN");
                    };
                    let mut params = Params::new();
                    params.insert("v".into(), v);
                    evaluate(&ret.items[0].expression, &Row::new(), &params)
                };
                let max = MAX_VALUE_NESTING;
                assert!(eval("[$v]", nested(max - 1)).is_ok());
                assert!(eval("{a: $v}", nested(max - 1)).is_ok());
                assert!(eval("[1, $v, 'x']", nested(max - 1)).is_ok());
                for query in ["[$v]", "{a: $v}", "[1, $v, 'x']", "[[$v]]"] {
                    let error = eval(query, nested(max)).unwrap_err();
                    assert!(
                        error.message.contains("nests more than"),
                        "{query}: {error:?}"
                    );
                }
                // Flat lists and scalars are not walked into.
                assert!(eval("[$v, 2, 3]", RuntimeValue::Integer(1)).is_ok());
            })
            .unwrap()
            .join()
            .unwrap();
    }

    fn row_with(bindings: &[(&str, RuntimeValue)]) -> Row {
        let mut r = Row::new();
        for (k, v) in bindings {
            r.set(*k, v.clone());
        }
        r
    }

    /// `property_take` on a node another row still holds copies the
    /// property and leaves the shared node whole; on the only holder it
    /// moves it out. Both answer the same value.
    #[test]
    fn property_take_on_a_shared_node_leaves_it_whole() {
        let node = Arc::new(NodeValue {
            heap: Default::default(),
            id: namidb_core::id::NodeId::new(),
            labels: Default::default(),
            properties: [("k".to_string(), RuntimeValue::String("v".into()))]
                .into_iter()
                .collect(),
        });
        let held = RuntimeValue::Node(node.clone());
        assert_eq!(
            property_take(RuntimeValue::Node(node.clone()), "k"),
            RuntimeValue::String("v".into())
        );
        assert_eq!(property_take(held.clone(), "missing"), RuntimeValue::Null);
        assert_eq!(node.properties.len(), 1);
        drop(held);
        assert_eq!(
            property_take(RuntimeValue::Node(node), "k"),
            RuntimeValue::String("v".into())
        );
    }

    fn eval_str(src: &str, row: &Row, params: &Params) -> RuntimeValue {
        let q = parse(&format!("RETURN {} AS r", src)).unwrap();
        let item = match &q.head.clauses[0] {
            crate::parser::Clause::Return(r) => &r.items[0].expression,
            _ => panic!(),
        };
        evaluate(item, row, params).unwrap()
    }

    /// A typed vector subscripts like the float list it prints as.
    #[test]
    fn a_typed_vector_subscripts_like_its_float_list() {
        let mut params = Params::new();
        params.insert("v".into(), RuntimeValue::Vector(vec![0.5, -1.25, 2.0]));
        let row = Row::new();
        assert_eq!(eval_str("$v[0]", &row, &params), RuntimeValue::Float(0.5));
        assert_eq!(eval_str("$v[-1]", &row, &params), RuntimeValue::Float(2.0));
        assert_eq!(eval_str("$v[3]", &row, &params), RuntimeValue::Null);
        let row = row_with(&[("x", RuntimeValue::Vector(vec![0.5, -1.25, 2.0]))]);
        assert_eq!(
            eval_str("x[1]", &row, &Params::new()),
            RuntimeValue::Float(-1.25)
        );
    }

    /// `reduce`, list comprehensions and quantifiers clone the row per
    /// element; with the deadline (or the cancel flag) already fired their
    /// loops must stop on the first probe instead of walking the list.
    #[tokio::test]
    async fn list_binding_loops_stop_on_a_fired_guard() {
        let mut params = Params::new();
        params.insert(
            "xs".into(),
            RuntimeValue::List((0..10_000).map(RuntimeValue::Integer).collect()),
        );
        let exprs = [
            "reduce(acc = 0, x IN $xs | acc + x)",
            "[x IN $xs WHERE x > 0 | x * 2]",
            "all(x IN $xs WHERE x >= 0)",
        ];
        for src in exprs {
            let q = parse(&format!("RETURN {} AS r", src)).unwrap();
            let item = match &q.head.clauses[0] {
                crate::parser::Clause::Return(r) => r.items[0].expression.clone(),
                _ => panic!(),
            };
            let past = std::time::Instant::now() - std::time::Duration::from_millis(1);
            let err = namidb_storage::cancel::with_deadline(Some(past), async {
                evaluate(&item, &Row::new(), &params).unwrap_err()
            })
            .await;
            assert_eq!(err.kind, EvalErrorKind::Timeout, "{src}: {err:?}");
            let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
            let err = namidb_storage::cancel::with_cancel_flag(flag, async {
                evaluate(&item, &Row::new(), &params).unwrap_err()
            })
            .await;
            assert_eq!(err.kind, EvalErrorKind::Cancelled, "{src}: {err:?}");
            // Unguarded the same expression evaluates.
            assert!(evaluate(&item, &Row::new(), &params).is_ok(), "{src}");
        }
    }

    #[test]
    fn arith_int_add() {
        let r = eval_str("1 + 2", &Row::new(), &Params::new());
        assert_eq!(r, RuntimeValue::Integer(3));
    }

    #[test]
    fn timestamp_returns_epoch_millis() {
        let r = eval_str("timestamp()", &Row::new(), &Params::new());
        match r {
            // Sanity: after 2023-01-01T00:00:00Z in milliseconds.
            RuntimeValue::Integer(ms) => assert!(ms > 1_672_531_200_000, "too small: {ms}"),
            other => panic!("timestamp() should be an integer, got {other:?}"),
        }
    }

    #[test]
    fn arith_int_float_promotion() {
        let r = eval_str("1 + 2.5", &Row::new(), &Params::new());
        assert_eq!(r, RuntimeValue::Float(3.5));
    }

    #[test]
    fn bytes_equality_compares_payloads() {
        assert!(is_equal(
            &RuntimeValue::Bytes(vec![0, 1, 255]),
            &RuntimeValue::Bytes(vec![0, 1, 255])
        ));
        assert!(!is_equal(
            &RuntimeValue::Bytes(vec![0, 1, 255]),
            &RuntimeValue::Bytes(vec![0, 2, 255])
        ));
    }

    #[test]
    fn null_propagates_through_arith() {
        let r = eval_str("1 + NULL", &Row::new(), &Params::new());
        assert!(r.is_null());
    }

    #[test]
    fn three_valued_and_or() {
        assert_eq!(
            eval_str("TRUE AND FALSE", &Row::new(), &Params::new()),
            RuntimeValue::Bool(false)
        );
        assert_eq!(
            eval_str("TRUE AND NULL", &Row::new(), &Params::new()),
            RuntimeValue::Null
        );
        assert_eq!(
            eval_str("FALSE AND NULL", &Row::new(), &Params::new()),
            RuntimeValue::Bool(false)
        );
        assert_eq!(
            eval_str("TRUE OR NULL", &Row::new(), &Params::new()),
            RuntimeValue::Bool(true)
        );
        assert_eq!(
            eval_str("NULL OR NULL", &Row::new(), &Params::new()),
            RuntimeValue::Null
        );
    }

    #[test]
    fn in_list_with_null() {
        assert_eq!(
            eval_str("1 IN [1, 2, 3]", &Row::new(), &Params::new()),
            RuntimeValue::Bool(true)
        );
        assert_eq!(
            eval_str("5 IN [1, 2, 3]", &Row::new(), &Params::new()),
            RuntimeValue::Bool(false)
        );
        assert_eq!(
            eval_str("5 IN [1, NULL, 3]", &Row::new(), &Params::new()),
            RuntimeValue::Null
        );
    }

    #[test]
    fn is_null_returns_bool() {
        assert_eq!(
            eval_str("NULL IS NULL", &Row::new(), &Params::new()),
            RuntimeValue::Bool(true)
        );
        assert_eq!(
            eval_str("1 IS NOT NULL", &Row::new(), &Params::new()),
            RuntimeValue::Bool(true)
        );
    }

    #[test]
    fn property_access_on_node() {
        let mut props = BTreeMap::new();
        props.insert("name".into(), RuntimeValue::String("Ada".into()));
        let node = RuntimeValue::Node(Arc::new(NodeValue {
            heap: Default::default(),
            id: namidb_core::id::NodeId::new(),
            labels: std::iter::once("Person".to_string())
                .collect::<std::collections::BTreeSet<_>>()
                .into(),
            properties: props.into(),
        }));
        let row = row_with(&[("a", node)]);
        let r = eval_str("a.name", &row, &Params::new());
        assert_eq!(r, RuntimeValue::String("Ada".into()));
        let r = eval_str("a.missing", &row, &Params::new());
        assert!(r.is_null());
    }

    #[test]
    fn parameter_lookup() {
        let mut params = Params::new();
        params.insert("x".into(), RuntimeValue::Integer(7));
        let r = eval_str("$x", &Row::new(), &params);
        assert_eq!(r, RuntimeValue::Integer(7));
    }

    /// 3.7: `<` between maps and NaN inside containers, as Neo4j 5.26
    /// answers the same expressions.
    #[test]
    fn maps_compare_by_size_keys_then_values() {
        let cases = [
            ("{a:1} < {a:2}", RuntimeValue::Bool(true)),
            ("{a:1} < {b:1}", RuntimeValue::Bool(true)),
            ("{a:1} < {a:1, b:2}", RuntimeValue::Bool(true)),
            ("{a:1, b:2} < {a:1}", RuntimeValue::Bool(false)),
            ("{z:1} < {a:1, b:1}", RuntimeValue::Bool(true)),
            ("{b:1, c:1} < {a:1, z:1}", RuntimeValue::Bool(false)),
            ("{a:2, b:1} < {a:1, c:1}", RuntimeValue::Bool(true)),
            ("{a:1, b:'x'} < {a:2, b:1}", RuntimeValue::Bool(true)),
            ("{a:1, b:0.0/0} < {a:2, b:1}", RuntimeValue::Bool(true)),
            ("{a:1} <= {a:1.0}", RuntimeValue::Bool(true)),
            ("{a:1} < {a:1.0}", RuntimeValue::Bool(false)),
            ("{} <= {}", RuntimeValue::Bool(true)),
            ("{a:{x:1}} < {a:{x:2}}", RuntimeValue::Bool(true)),
            ("[{a:1}] < [{a:2}]", RuntimeValue::Bool(true)),
            ("{a:'x', b:1} < {a:1, b:2}", RuntimeValue::Null),
            ("{a:null} < {a:1}", RuntimeValue::Null),
            ("{a:0.0/0} < {a:1}", RuntimeValue::Null),
            ("{a:1} < 1", RuntimeValue::Null),
            ("[0.0/0] < [1]", RuntimeValue::Null),
            ("[1, 0.0/0] < [2, 1]", RuntimeValue::Bool(true)),
            ("0.0/0 < 1", RuntimeValue::Bool(false)),
        ];
        for (src, want) in cases {
            assert_eq!(eval_str(src, &Row::new(), &Params::new()), want, "{src}");
        }
    }

    /// 3.7: `ORDER BY` / `min` / `max` order maps as `<` does.
    #[test]
    fn maps_sort_by_size_keys_then_values() {
        let none = Params::new();
        let RuntimeValue::List(mut maps) = eval_str(
            "[{z:1}, {a:1, b:1}, {a:2}, {b:0}, {}, {a:1, c:0}, {a:1, b:null}]",
            &Row::new(),
            &none,
        ) else {
            panic!("a list")
        };
        maps.sort_by(|a, b| order_for_sort(a, b, false));
        let want = eval_str(
            "[{}, {a:2}, {b:0}, {z:1}, {a:1, b:1}, {a:1, b:null}, {a:1, c:0}]",
            &Row::new(),
            &none,
        );
        assert_eq!(RuntimeValue::List(maps), want);
    }

    #[test]
    fn normalize_and_value_type() {
        let s = |x: &str| RuntimeValue::String(x.into());
        let cases = [
            ("normalize('A\u{30A}') = '\u{C5}'", RuntimeValue::Bool(true)),
            (
                "normalize('\u{C5}', NFD) = 'A\u{30A}'",
                RuntimeValue::Bool(true),
            ),
            ("normalize('\u{FB01}', nfkc)", s("fi")),
            ("normalize('\u{FB01}', NFKD)", s("fi")),
            ("normalize(null)", RuntimeValue::Null),
            ("valueType(1)", s("INTEGER NOT NULL")),
            ("valueType(null)", s("NULL")),
            (
                "valueType([1, 'a', null])",
                s("LIST<STRING | INTEGER> NOT NULL"),
            ),
        ];
        for (src, want) in cases {
            assert_eq!(eval_str(src, &Row::new(), &Params::new()), want, "{src}");
        }
        assert!(eval_err("normalize(1)").contains("expects a string"));
    }

    #[test]
    fn order_cmp_int_vs_float() {
        assert_eq!(
            eval_str("1 < 2.5", &Row::new(), &Params::new()),
            RuntimeValue::Bool(true)
        );
    }

    #[test]
    fn null_sorts_last_ascending_first_descending() {
        let n = RuntimeValue::Null;
        let v = RuntimeValue::Integer(1);
        // Ascending: NULL is the larger value → sorts after non-null.
        assert_eq!(order_for_sort(&n, &v, false), Ordering::Greater);
        assert_eq!(order_for_sort(&v, &n, false), Ordering::Less);
        // Descending: reversed → NULL sorts before non-null (first).
        assert_eq!(order_for_sort(&n, &v, true), Ordering::Less);
        assert_eq!(order_for_sort(&v, &n, true), Ordering::Greater);
        // Two nulls tie in both directions.
        assert_eq!(order_for_sort(&n, &n, false), Ordering::Equal);
        assert_eq!(order_for_sort(&n, &n, true), Ordering::Equal);
    }

    #[test]
    fn string_concat_via_plus() {
        assert_eq!(
            eval_str("'hello' + ' ' + 'world'", &Row::new(), &Params::new()),
            RuntimeValue::String("hello world".into())
        );
    }

    /// Evaluate an expression expecting an error; returns the message.
    fn eval_err(src: &str) -> String {
        let q = parse(&format!("RETURN {} AS r", src)).unwrap();
        let item = match &q.head.clauses[0] {
            crate::parser::Clause::Return(r) => &r.items[0].expression,
            _ => panic!(),
        };
        evaluate(item, &Row::new(), &Params::new())
            .unwrap_err()
            .message
    }

    /// NDB-11: string + structural value is a type error, never the Debug
    /// representation leaking into the result as silently corrupt data.
    #[test]
    fn string_plus_scalar_coerces_and_structural_errors() {
        assert_eq!(
            eval_str("'a' + 1", &Row::new(), &Params::new()),
            RuntimeValue::String("a1".into())
        );
        assert_eq!(
            eval_str("1 + 'a'", &Row::new(), &Params::new()),
            RuntimeValue::String("1a".into())
        );
        assert_eq!(
            eval_str("'a' + true", &Row::new(), &Params::new()),
            RuntimeValue::String("atrue".into())
        );
        assert_eq!(
            eval_str("'v' + 1.5", &Row::new(), &Params::new()),
            RuntimeValue::String("v1.5".into())
        );
        let msg = eval_err("'texto' + {a: 1}");
        assert!(
            msg.contains("cannot apply `+` between STRING and MAP"),
            "{msg}"
        );
        // NULL propagation is unchanged.
        assert_eq!(
            eval_str("'a' + NULL", &Row::new(), &Params::new()),
            RuntimeValue::Null
        );
    }

    #[test]
    fn list_plus_follows_cypher_concat_semantics() {
        assert_eq!(
            eval_str("[1] + [2, 3]", &Row::new(), &Params::new()),
            RuntimeValue::List(vec![
                RuntimeValue::Integer(1),
                RuntimeValue::Integer(2),
                RuntimeValue::Integer(3)
            ])
        );
        assert_eq!(
            eval_str("[1] + 2", &Row::new(), &Params::new()),
            RuntimeValue::List(vec![RuntimeValue::Integer(1), RuntimeValue::Integer(2)])
        );
        assert_eq!(
            eval_str("'a' + [1]", &Row::new(), &Params::new()),
            RuntimeValue::List(vec![
                RuntimeValue::String("a".into()),
                RuntimeValue::Integer(1)
            ])
        );
    }

    /// NDB-05: reduce() folds with the accumulator rebound per element.
    #[test]
    fn reduce_folds_lists() {
        assert_eq!(
            eval_str(
                "reduce(acc = 1.0, x IN [0.5, 0.8] | acc * x)",
                &Row::new(),
                &Params::new()
            ),
            RuntimeValue::Float((1.0_f64 * 0.5) * 0.8)
        );
        assert_eq!(
            eval_str(
                "reduce(s = 0, x IN [1, 2, 3] | s + x)",
                &Row::new(),
                &Params::new()
            ),
            RuntimeValue::Integer(6)
        );
        // Empty list -> init untouched; NULL list -> NULL.
        assert_eq!(
            eval_str(
                "reduce(s = 42, x IN [] | s + x)",
                &Row::new(),
                &Params::new()
            ),
            RuntimeValue::Integer(42)
        );
        assert_eq!(
            eval_str(
                "reduce(s = 0, x IN NULL | s + x)",
                &Row::new(),
                &Params::new()
            ),
            RuntimeValue::Null
        );
        // String building works through the concat rules.
        assert_eq!(
            eval_str(
                "reduce(s = '', w IN ['a', 'b', 'c'] | s + w)",
                &Row::new(),
                &Params::new()
            ),
            RuntimeValue::String("abc".into())
        );
        let msg = eval_err("reduce(s = 0, x IN 7 | s + x)");
        assert!(msg.contains("reduce() requires a list"), "{msg}");
    }

    #[test]
    fn tostring_scalars_only_iso_for_temporals() {
        assert_eq!(
            eval_str("toString(date('2026-08-28'))", &Row::new(), &Params::new()),
            RuntimeValue::String("2026-08-28".into())
        );
        assert_eq!(
            eval_str("'d: ' + date('2026-08-28')", &Row::new(), &Params::new()),
            RuntimeValue::String("d: 2026-08-28".into())
        );
        let msg = eval_err("toString({a: 1})");
        assert!(msg.contains("toString() expects a scalar"), "{msg}");
    }

    #[test]
    fn coalesce_picks_first_non_null() {
        let r = eval_str("coalesce(NULL, NULL, 42)", &Row::new(), &Params::new());
        assert_eq!(r, RuntimeValue::Integer(42));
    }

    #[test]
    fn integer_division_by_zero_errors() {
        let q = parse("RETURN 1 / 0 AS r").unwrap();
        let item = match &q.head.clauses[0] {
            crate::parser::Clause::Return(r) => &r.items[0].expression,
            _ => panic!(),
        };
        let err = evaluate(item, &Row::new(), &Params::new()).unwrap_err();
        assert!(err.message.contains("division"));
    }

    #[test]
    fn case_expression_matches_branch() {
        let r = eval_str(
            "CASE WHEN 1 = 2 THEN 'a' WHEN 2 > 1 THEN 'b' ELSE 'c' END",
            &Row::new(),
            &Params::new(),
        );
        assert_eq!(r, RuntimeValue::String("b".into()));
    }

    // ─── `=~` regex match (Neo4j whole-string semantics) ──────────

    #[test]
    fn regex_match_is_whole_string_not_substring() {
        // The regression: `=~` used to be substring `contains`, so this
        // bare-substring pattern wrongly matched. It must now be false.
        assert_eq!(
            eval_str("'hello' =~ 'ell'", &Row::new(), &Params::new()),
            RuntimeValue::Bool(false)
        );
        // A pattern that spans the whole string matches.
        assert_eq!(
            eval_str("'hello' =~ 'h.*o'", &Row::new(), &Params::new()),
            RuntimeValue::Bool(true)
        );
        assert_eq!(
            eval_str("'hello' =~ 'hello'", &Row::new(), &Params::new()),
            RuntimeValue::Bool(true)
        );
    }

    #[test]
    fn regex_match_classes_and_quantifiers() {
        assert_eq!(
            eval_str("'abc123' =~ '[a-z]+[0-9]+'", &Row::new(), &Params::new()),
            RuntimeValue::Bool(true)
        );
        assert_eq!(
            eval_str("'abc' =~ '[0-9]+'", &Row::new(), &Params::new()),
            RuntimeValue::Bool(false)
        );
    }

    #[test]
    fn regex_match_alternation_is_anchored() {
        // `^(?:cat|dog)$`: a top-level alternation binds under both anchors.
        assert_eq!(
            eval_str("'cat' =~ 'cat|dog'", &Row::new(), &Params::new()),
            RuntimeValue::Bool(true)
        );
        // Trailing char fails because the match must cover the whole string.
        assert_eq!(
            eval_str("'cats' =~ 'cat|dog'", &Row::new(), &Params::new()),
            RuntimeValue::Bool(false)
        );
    }

    #[test]
    fn regex_match_inline_case_insensitive_flag() {
        assert_eq!(
            eval_str("'HELLO' =~ '(?i)hello'", &Row::new(), &Params::new()),
            RuntimeValue::Bool(true)
        );
    }

    #[test]
    fn regex_match_non_string_operand_is_null() {
        assert!(eval_str("123 =~ '1'", &Row::new(), &Params::new()).is_null());
    }

    #[test]
    fn regex_match_invalid_pattern_errors() {
        let err = eval_expr_err("'x' =~ '['");
        assert!(
            err.message.contains("invalid regular expression"),
            "unexpected message: {}",
            err.message
        );
    }

    // ─── scalar string / math / list builtins ─────────────────────

    fn s(src: &str) -> RuntimeValue {
        eval_str(src, &Row::new(), &Params::new())
    }
    fn ints(xs: &[i64]) -> RuntimeValue {
        RuntimeValue::List(xs.iter().map(|n| RuntimeValue::Integer(*n)).collect())
    }
    fn strs(xs: &[&str]) -> RuntimeValue {
        RuntimeValue::List(
            xs.iter()
                .map(|x| RuntimeValue::String((*x).into()))
                .collect(),
        )
    }

    #[test]
    fn builtin_substring() {
        assert_eq!(
            s("substring('hello', 1, 3)"),
            RuntimeValue::String("ell".into())
        );
        assert_eq!(
            s("substring('hello', 2)"),
            RuntimeValue::String("llo".into())
        );
        // length past the end clamps to the end rather than erroring.
        assert_eq!(
            s("substring('hi', 1, 99)"),
            RuntimeValue::String("i".into())
        );
        assert!(s("substring(NULL, 0)").is_null());
        assert!(eval_expr_err("substring('x', -1)")
            .message
            .contains("non-negative"));
    }

    #[test]
    fn builtin_left_right() {
        assert_eq!(s("left('hello', 3)"), RuntimeValue::String("hel".into()));
        assert_eq!(s("right('hello', 3)"), RuntimeValue::String("llo".into()));
        // n beyond the length returns the whole string.
        assert_eq!(s("left('hi', 9)"), RuntimeValue::String("hi".into()));
    }

    #[test]
    fn builtin_trims_and_reverse() {
        assert_eq!(s("ltrim('  hi ')"), RuntimeValue::String("hi ".into()));
        assert_eq!(s("rtrim(' hi  ')"), RuntimeValue::String(" hi".into()));
        assert_eq!(s("reverse('abc')"), RuntimeValue::String("cba".into()));
        assert_eq!(s("reverse([1, 2, 3])"), ints(&[3, 2, 1]));
    }

    #[test]
    fn builtin_replace_and_split() {
        assert_eq!(
            s("replace('a-b-c', '-', ':')"),
            RuntimeValue::String("a:b:c".into())
        );
        assert_eq!(s("split('a,b,c', ',')"), strs(&["a", "b", "c"]));
        assert_eq!(s("split('abc', '')"), strs(&["a", "b", "c"]));
    }

    #[test]
    fn builtin_round_floor_ceil_sqrt() {
        assert_eq!(s("round(2.4)"), RuntimeValue::Float(2.0));
        assert_eq!(s("round(2.6)"), RuntimeValue::Float(3.0));
        assert_eq!(s("floor(2.9)"), RuntimeValue::Float(2.0));
        assert_eq!(s("ceil(2.1)"), RuntimeValue::Float(3.0));
        // integer argument is promoted to Float first.
        assert_eq!(s("sqrt(9)"), RuntimeValue::Float(3.0));
    }

    #[test]
    fn builtin_sign() {
        assert_eq!(s("sign(-5)"), RuntimeValue::Integer(-1));
        assert_eq!(s("sign(0)"), RuntimeValue::Integer(0));
        assert_eq!(s("sign(3.2)"), RuntimeValue::Integer(1));
    }

    #[test]
    fn builtin_toboolean() {
        assert_eq!(s("toBoolean('TRUE')"), RuntimeValue::Bool(true));
        assert_eq!(s("toBoolean('false')"), RuntimeValue::Bool(false));
        assert_eq!(s("toBoolean(0)"), RuntimeValue::Bool(false));
        assert!(s("toBoolean('nope')").is_null());
    }

    #[test]
    fn builtin_range() {
        assert_eq!(s("range(0, 3)"), ints(&[0, 1, 2, 3]));
        assert_eq!(s("range(0, 10, 2)"), ints(&[0, 2, 4, 6, 8, 10]));
        assert_eq!(s("range(3, 0, -1)"), ints(&[3, 2, 1, 0]));
        assert!(eval_expr_err("range(0, 5, 0)").message.contains("non-zero"));
    }

    #[test]
    fn list_index_negative() {
        let r = eval_str("[10, 20, 30][-1]", &Row::new(), &Params::new());
        assert_eq!(r, RuntimeValue::Integer(30));
    }

    #[test]
    fn list_range_slice() {
        let r = eval_str("[1, 2, 3, 4, 5][1..3]", &Row::new(), &Params::new());
        assert_eq!(
            r,
            RuntimeValue::List(vec![RuntimeValue::Integer(2), RuntimeValue::Integer(3)])
        );
    }

    #[test]
    fn list_comprehension_projection_only() {
        let r = eval_str("[x IN [1, 2, 3] | x * 2]", &Row::new(), &Params::new());
        assert_eq!(
            r,
            RuntimeValue::List(vec![
                RuntimeValue::Integer(2),
                RuntimeValue::Integer(4),
                RuntimeValue::Integer(6),
            ])
        );
    }

    #[test]
    fn list_comprehension_predicate_only() {
        let r = eval_str(
            "[x IN [1, 2, 3, 4] WHERE x > 2]",
            &Row::new(),
            &Params::new(),
        );
        assert_eq!(
            r,
            RuntimeValue::List(vec![RuntimeValue::Integer(3), RuntimeValue::Integer(4)])
        );
    }

    #[test]
    fn list_comprehension_predicate_and_projection() {
        let r = eval_str(
            "[x IN [1, 2, 3, 4] WHERE x % 2 = 0 | x * 10]",
            &Row::new(),
            &Params::new(),
        );
        assert_eq!(
            r,
            RuntimeValue::List(vec![RuntimeValue::Integer(20), RuntimeValue::Integer(40)])
        );
    }

    #[test]
    fn list_quantifiers_aggregate_predicates() {
        let t = |src: &str| eval_str(src, &Row::new(), &Params::new());
        // all
        assert_eq!(t("all(x IN [1,2,3] WHERE x > 0)"), RuntimeValue::Bool(true));
        assert_eq!(
            t("all(x IN [1,2,3] WHERE x > 1)"),
            RuntimeValue::Bool(false)
        );
        // any
        assert_eq!(t("any(x IN [1,2,3] WHERE x = 2)"), RuntimeValue::Bool(true));
        assert_eq!(
            t("any(x IN [1,2,3] WHERE x > 9)"),
            RuntimeValue::Bool(false)
        );
        // none
        assert_eq!(
            t("none(x IN [1,2,3] WHERE x > 9)"),
            RuntimeValue::Bool(true)
        );
        assert_eq!(
            t("none(x IN [1,2,3] WHERE x = 2)"),
            RuntimeValue::Bool(false)
        );
        // single
        assert_eq!(
            t("single(x IN [1,2,3] WHERE x = 2)"),
            RuntimeValue::Bool(true)
        );
        assert_eq!(
            t("single(x IN [1,2,3] WHERE x > 1)"),
            RuntimeValue::Bool(false)
        );
        // empty list: all/none vacuously true, any/single false
        assert_eq!(t("all(x IN [] WHERE x > 0)"), RuntimeValue::Bool(true));
        assert_eq!(t("any(x IN [] WHERE x > 0)"), RuntimeValue::Bool(false));
        assert_eq!(t("none(x IN [] WHERE x > 0)"), RuntimeValue::Bool(true));
        assert_eq!(t("single(x IN [] WHERE x > 0)"), RuntimeValue::Bool(false));
        // null list → null
        assert!(t("all(x IN null WHERE x > 0)").is_null());
    }

    #[test]
    fn list_comprehension_null_list_returns_null() {
        let r = eval_str("[x IN NULL | x]", &Row::new(), &Params::new());
        assert!(r.is_null());
    }

    #[test]
    fn datetime_no_args_returns_datetime_value() {
        let r = eval_str("datetime()", &Row::new(), &Params::new());
        assert!(matches!(r, RuntimeValue::DateTime(_)));
    }

    #[test]
    fn datetime_parses_rfc3339_string() {
        let r = eval_str(
            "datetime('2024-01-02T03:04:05Z')",
            &Row::new(),
            &Params::new(),
        );
        // 2024-01-02T03:04:05Z == 1_704_164_645 s since the epoch.
        assert_eq!(r, RuntimeValue::DateTime(1_704_164_645_000_000));
    }

    #[test]
    fn datetime_of_null_is_null() {
        let r = eval_str("datetime(null)", &Row::new(), &Params::new());
        assert!(r.is_null());
    }

    #[test]
    fn date_parses_iso_date_to_days_since_epoch() {
        let r = eval_str("date('1970-01-02')", &Row::new(), &Params::new());
        assert_eq!(r, RuntimeValue::Date(1));
    }

    #[test]
    fn date_no_args_returns_date_value() {
        let r = eval_str("date()", &Row::new(), &Params::new());
        assert!(matches!(r, RuntimeValue::Date(_)));
    }

    #[test]
    fn list_comprehension_can_reference_outer_row() {
        let row = row_with(&[("threshold", RuntimeValue::Integer(2))]);
        let r = eval_str(
            "[x IN [1, 2, 3, 4] WHERE x > threshold | x]",
            &row,
            &Params::new(),
        );
        assert_eq!(
            r,
            RuntimeValue::List(vec![RuntimeValue::Integer(3), RuntimeValue::Integer(4)])
        );
    }

    #[test]
    fn dot_underscore_id_on_node_returns_uuid_string() {
        let id = namidb_core::id::NodeId::new();
        let node = RuntimeValue::Node(Arc::new(NodeValue {
            heap: Default::default(),
            id,
            labels: std::iter::once("Person".to_string())
                .collect::<std::collections::BTreeSet<_>>()
                .into(),
            properties: Default::default(),
        }));
        let row = row_with(&[("a", node)]);
        let r = eval_str("a._id", &row, &Params::new());
        assert_eq!(r, RuntimeValue::String(id.to_string()));
    }

    #[test]
    fn dot_id_on_node_returns_user_property_not_internal_id() {
        // Regression: `id` was previously aliased to the internal NodeId.
        // After the rename to `_id`, plain `id` must surface the
        // user-owned property value verbatim.
        let id = namidb_core::id::NodeId::new();
        let mut props = BTreeMap::new();
        props.insert("id".into(), RuntimeValue::String("external-42".into()));
        let node = RuntimeValue::Node(Arc::new(NodeValue {
            heap: Default::default(),
            id,
            labels: std::iter::once("Person".to_string())
                .collect::<std::collections::BTreeSet<_>>()
                .into(),
            properties: props.into(),
        }));
        let row = row_with(&[("a", node)]);
        let r = eval_str("a.id", &row, &Params::new());
        assert_eq!(r, RuntimeValue::String("external-42".into()));
    }

    #[test]
    fn dot_id_on_node_without_property_returns_null() {
        // No user-defined `id` property → accessor must yield Null, not
        // fall back to the internal NodeId.
        let node = RuntimeValue::Node(Arc::new(NodeValue {
            heap: Default::default(),
            id: namidb_core::id::NodeId::new(),
            labels: std::iter::once("Person".to_string())
                .collect::<std::collections::BTreeSet<_>>()
                .into(),
            properties: Default::default(),
        }));
        let row = row_with(&[("a", node)]);
        let r = eval_str("a.id", &row, &Params::new());
        assert_eq!(r, RuntimeValue::Null);
    }

    #[test]
    fn label_eq_internal_function() {
        let node = RuntimeValue::Node(Arc::new(NodeValue {
            heap: Default::default(),
            id: namidb_core::id::NodeId::new(),
            labels: std::iter::once("Person".to_string())
                .collect::<std::collections::BTreeSet<_>>()
                .into(),
            properties: Default::default(),
        }));
        let row = row_with(&[("a", node)]);
        let q = parse("RETURN __label_eq(a, 'Person') AS r").unwrap();
        let expr = match &q.head.clauses[0] {
            crate::parser::Clause::Return(r) => &r.items[0].expression,
            _ => panic!(),
        };
        let r = evaluate(expr, &row, &Params::new()).unwrap();
        assert_eq!(r, RuntimeValue::Bool(true));
    }

    // ─── vector() constructor ─────────────────────────────────────

    fn eval_expr_err(src: &str) -> EvalError {
        let q = parse(&format!("RETURN {} AS r", src)).unwrap();
        let item = match &q.head.clauses[0] {
            crate::parser::Clause::Return(r) => &r.items[0].expression,
            _ => panic!(),
        };
        evaluate(item, &Row::new(), &Params::new()).unwrap_err()
    }

    #[test]
    fn vector_from_float_list() {
        let r = eval_str("vector([0.1, 0.2, 0.3])", &Row::new(), &Params::new());
        assert_eq!(r, RuntimeValue::Vector(vec![0.1_f32, 0.2_f32, 0.3_f32]));
    }

    #[test]
    fn vector_from_integer_list_promotes_to_f32() {
        let r = eval_str("vector([1, 2, 3])", &Row::new(), &Params::new());
        assert_eq!(r, RuntimeValue::Vector(vec![1.0_f32, 2.0_f32, 3.0_f32]));
    }

    #[test]
    fn vector_from_mixed_int_float_list() {
        let r = eval_str("vector([1, 2.5, 3])", &Row::new(), &Params::new());
        assert_eq!(r, RuntimeValue::Vector(vec![1.0_f32, 2.5_f32, 3.0_f32]));
    }

    #[test]
    fn vector_empty_list() {
        let r = eval_str("vector([])", &Row::new(), &Params::new());
        assert_eq!(r, RuntimeValue::Vector(Vec::new()));
    }

    #[test]
    fn vector_null_passthrough() {
        let r = eval_str("vector(NULL)", &Row::new(), &Params::new());
        assert!(r.is_null());
    }

    #[test]
    fn vector_idempotent_on_existing_vector() {
        // `vector(vec)` where `vec` is already a Vector — uses a parameter
        // because there is no Cypher literal for Vector. Idempotency keeps
        // composition (e.g. `vector(vector(x))`) safe.
        let mut params = Params::new();
        params.insert("v".into(), RuntimeValue::Vector(vec![1.0_f32, 2.0_f32]));
        let q = parse("RETURN vector($v) AS r").unwrap();
        let item = match &q.head.clauses[0] {
            crate::parser::Clause::Return(r) => &r.items[0].expression,
            _ => panic!(),
        };
        let r = evaluate(item, &Row::new(), &params).unwrap();
        assert_eq!(r, RuntimeValue::Vector(vec![1.0_f32, 2.0_f32]));
    }

    #[test]
    fn vector_rejects_non_numeric_element() {
        let err = eval_expr_err(r#"vector([1, "x", 3])"#);
        assert!(
            err.message.contains("vector()")
                && err.message.contains("STRING")
                && err.message.contains("index 1"),
            "unexpected message: {}",
            err.message
        );
    }

    #[test]
    fn vector_rejects_null_element() {
        let err = eval_expr_err("vector([1.0, NULL, 3.0])");
        assert!(
            err.message.contains("vector()")
                && err.message.contains("NULL")
                && err.message.contains("index 1"),
            "unexpected message: {}",
            err.message
        );
    }

    #[test]
    fn vector_rejects_non_list_argument() {
        let err = eval_expr_err(r#"vector("not a list")"#);
        assert!(
            err.message.contains("vector()") && err.message.contains("STRING"),
            "unexpected message: {}",
            err.message
        );
    }

    #[test]
    fn vector_requires_single_argument() {
        let err = eval_expr_err("vector([1.0], [2.0])");
        assert!(
            err.message.contains("vector") && err.message.contains("exactly 1"),
            "unexpected message: {}",
            err.message
        );
    }

    // ─── vector similarity / distance builtins ────────────────────

    #[test]
    fn builtin_vector_distances() {
        // Identical unit vectors: cosine 1.0.
        assert_eq!(
            s("cosine_similarity(vector([1.0, 0.0, 0.0]), vector([1.0, 0.0, 0.0]))"),
            RuntimeValue::Float(1.0)
        );
        // Orthogonal: cosine 0.0.
        assert_eq!(
            s("cosine_similarity(vector([1.0, 0.0]), vector([0.0, 1.0]))"),
            RuntimeValue::Float(0.0)
        );
        // Opposite direction: cosine -1.0.
        assert_eq!(
            s("cosine_similarity(vector([1.0, 0.0]), vector([-1.0, 0.0]))"),
            RuntimeValue::Float(-1.0)
        );
        // dot_product and euclidean_distance on exact-representable inputs.
        assert_eq!(
            s("dot_product(vector([1.0, 2.0, 3.0]), vector([4.0, 5.0, 6.0]))"),
            RuntimeValue::Float(32.0)
        );
        assert_eq!(
            s("euclidean_distance(vector([0.0, 0.0]), vector([3.0, 4.0]))"),
            RuntimeValue::Float(5.0)
        );
    }

    #[test]
    fn builtin_vector_accepts_bare_numeric_lists() {
        // A `$param` array arrives as a List, not a Vector, so the distance
        // builtins coerce numeric lists directly (no explicit `vector()` wrap).
        assert_eq!(
            s("cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0, 0.0])"),
            RuntimeValue::Float(1.0)
        );
        assert_eq!(
            s("euclidean_distance([0, 0], [3, 4])"),
            RuntimeValue::Float(5.0)
        );
    }

    #[test]
    fn one_argument_round_never_returns_negative_zero() {
        for src in ["round(-0.5)", "round(-0.4)", "round(-0.0)", "round(0.4)"] {
            match eval_str(src, &Row::new(), &Params::new()) {
                RuntimeValue::Float(f) => {
                    assert_eq!(f, 0.0, "{src}");
                    assert!(f.is_sign_positive(), "{src} gave -0.0");
                }
                other => panic!("{src}: {other:?}"),
            }
        }
        assert_eq!(
            eval_str("round(-2.5)", &Row::new(), &Params::new()),
            RuntimeValue::Float(-2.0)
        );
    }

    #[test]
    fn cosine_over_int8_approximates_exact_f32() {
        use namidb_core::quantize::quantize_i8;
        // A stored vector quantized to int8, scored against an f32 query: the
        // asymmetric scorer dequantizes and must land close to the exact f32
        // cosine (the recall the int8 harness validated). Vectors arrive via
        // params because there is no Cypher literal for a Vector8.
        let stored = vec![0.2f32, -0.5, 0.9, 0.1, -0.3, 0.7, -0.15];
        let query = vec![0.1f32, -0.4, 0.8, 0.2, -0.2, 0.6, -0.1];
        let (codes, scale) = quantize_i8(&stored);

        let mut p_i8 = Params::new();
        p_i8.insert("emb".into(), RuntimeValue::Vector8 { codes, scale });
        p_i8.insert("q".into(), RuntimeValue::Vector(query.clone()));
        let int8_cos = eval_str("cosine_similarity($emb, $q)", &Row::new(), &p_i8);

        let mut p_f = Params::new();
        p_f.insert("emb".into(), RuntimeValue::Vector(stored));
        p_f.insert("q".into(), RuntimeValue::Vector(query));
        let exact_cos = eval_str("cosine_similarity($emb, $q)", &Row::new(), &p_f);

        match (int8_cos, exact_cos) {
            (RuntimeValue::Float(a), RuntimeValue::Float(b)) => {
                assert!((a - b).abs() < 0.01, "int8 cosine {a} vs exact {b}");
            }
            other => panic!("expected floats, got {other:?}"),
        }

        // size() over an int8 vector returns its dimension.
        let (codes, scale) = quantize_i8(&[0.1f32, 0.2, 0.3]);
        let mut p = Params::new();
        p.insert("emb".into(), RuntimeValue::Vector8 { codes, scale });
        assert_eq!(
            eval_str("size($emb)", &Row::new(), &p),
            RuntimeValue::Integer(3)
        );
    }

    #[test]
    fn builtin_vector_null_propagates() {
        assert!(s("cosine_similarity(NULL, vector([1.0, 0.0]))").is_null());
        assert!(s("dot_product(vector([1.0]), NULL)").is_null());
    }

    #[test]
    fn builtin_vector_zero_magnitude_is_null() {
        // Cosine is undefined when a vector has zero magnitude.
        assert!(s("cosine_similarity(vector([0.0, 0.0]), vector([1.0, 1.0]))").is_null());
    }

    #[test]
    fn builtin_bm25_scores_and_propagates_null() {
        // A matching term scores positive; no match is zero.
        match s("bm25('the quick brown fox', 'fox')") {
            RuntimeValue::Float(x) => assert!(x > 0.0, "expected positive, got {x}"),
            other => panic!("expected Float, got {other:?}"),
        }
        match s("bm25('the quick brown fox', 'elephant')") {
            RuntimeValue::Float(x) => assert_eq!(x, 0.0),
            other => panic!("expected Float, got {other:?}"),
        }
        // NULL propagates (three-valued logic).
        assert!(s("bm25(NULL, 'fox')").is_null());
        assert!(s("bm25('fox', NULL)").is_null());
    }

    #[test]
    fn builtin_bm25_type_error() {
        let err = eval_expr_err("bm25('doc', 42)");
        assert!(
            err.message.contains("two strings"),
            "unexpected message: {}",
            err.message
        );
    }

    #[test]
    fn builtin_vector_dimension_mismatch_errors() {
        let err = eval_expr_err("cosine_similarity(vector([1.0, 2.0]), vector([1.0]))");
        assert!(
            err.message.contains("same dimension"),
            "unexpected message: {}",
            err.message
        );
    }

    #[test]
    fn builtin_vector_wrong_arity_errors() {
        let err = eval_expr_err("dot_product(vector([1.0]))");
        assert!(
            err.message.contains("exactly 2"),
            "unexpected message: {}",
            err.message
        );
    }

    #[test]
    fn builtin_size_of_vector_is_dimension() {
        assert_eq!(s("size(vector([1.0, 2.0, 3.0]))"), RuntimeValue::Integer(3));
    }
}

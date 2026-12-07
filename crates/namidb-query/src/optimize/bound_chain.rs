//! Start a multi-hop chain at the end an earlier clause bound (3.7).
//!
//! `MATCH (a:Person {id: $x}) WITH a MATCH (p:Person)-[:KNOWS]-(q)-[:KNOWS]-(a)`
//! lowers to a cross product of the bound `a` with a scan of every `Person`,
//! then walks `p -> q` from every scanned node and keeps the walks whose last
//! hop closes on `a` (a back-reference). The written pattern only names `a`
//! at its far end; the walk from `a` back to `p` reads the same rows from a
//! few adjacency lists instead of the whole label's.
//!
//! [`super::anchor_choice::apply_bound_endpoint_start`] does this for a
//! single hop. This pass takes a straight chain of two or more single hops:
//!
//! ```text
//! Expand(q -> a, back-reference)        Filter (chain filters)
//!   [Filter]                              Expand(q -> p, p's labels)
//!   Expand(p -> q)               ==>        Expand(a -> q, q's labels)
//!     CrossProduct(bound, scan p)             [Filter a's labels]
//!                                               bound
//! ```
//!
//! The rows are those of the left-to-right plan: every node keeps its label
//! check on the hop that now reaches it (the bound node's own, from the old
//! back-reference, moves into a filter on the bound side), a relationship
//! value carries its stored endpoints whatever the traversal direction, the
//! filters ride on top where pushdown sinks them again, and relationship
//! uniqueness is re-linked to the new hop order.
//!
//! Taken only when statistics price the walk from the bound end (per bound
//! row) no higher than the walk from the scan. Out of scope: OPTIONAL,
//! variable-length, shortest-path and path-bound hops, a back-reference
//! anywhere but on the last hop, and an unnamed hop whose uniqueness partner
//! would come after it. A first node whose filter pushdown folded into its
//! scan (`(p:Person {gender: 'x'})`) keeps that filter as the exact
//! expression it was folded from, on top of the walk
//! (`NAMIDB_ANCHOR_SCAN_PREDICATES=0` keeps the written plan for it).
//! `NAMIDB_ANCHOR_SELECTIVITY=0` turns the pass off.

use std::collections::BTreeSet;

use crate::cost::cardinality::branch_factor;
use crate::cost::StatsCatalog;
use crate::parser::ast::Expression;
use crate::parser::RelationshipDirection;
use crate::parser::RelationshipLength;
use crate::plan::{LogicalPlan, ShortestMode};

use super::anchor_choice::invert;
use super::and_chain;

pub fn apply_bound_chain_start(mut plan: LogicalPlan, catalog: &StatsCatalog) -> LogicalPlan {
    if !crate::exec::plan_routes::enabled(crate::exec::plan_routes::Route::AnchorSelectivity) {
        return plan;
    }
    visit(&mut plan, catalog);
    plan
}

fn visit(plan: &mut LogicalPlan, catalog: &StatsCatalog) {
    for child in plan.children_mut() {
        visit(child, catalog);
    }
    if let Some(rewritten) = start_chain_from_bound_end(plan, catalog) {
        *plan = rewritten;
    } else if let Some(rewritten) = start_chain_from_in_list(plan, catalog) {
        *plan = rewritten;
    }
}

/// One single hop of the chain, borrowed from the plan.
struct Hop<'p> {
    source: &'p String,
    edge_type: &'p Option<Vec<String>>,
    direction: RelationshipDirection,
    rel_alias: &'p Option<String>,
    target_alias: &'p String,
    target_labels: &'p Vec<String>,
    unique_rels: &'p Vec<String>,
}

/// A plain hop: single, required, no path or shortest-path binding.
fn plain_hop(plan: &LogicalPlan, back_reference_wanted: bool) -> Option<(Hop<'_>, &LogicalPlan)> {
    let LogicalPlan::Expand {
        input,
        source,
        edge_type,
        direction,
        rel_alias,
        target_alias,
        target_labels,
        length,
        optional: false,
        back_reference,
        shortest: ShortestMode::None,
        path_binding: None,
        unique_rels,
    } = plan
    else {
        return None;
    };
    if *back_reference != back_reference_wanted || !single_hop(length) || source == target_alias {
        return None;
    }
    Some((
        Hop {
            source,
            edge_type,
            direction: *direction,
            rel_alias,
            target_alias,
            target_labels,
            unique_rels,
        },
        input.as_ref(),
    ))
}

fn single_hop(length: &Option<RelationshipLength>) -> bool {
    length.is_none()
}

/// Average degree of a typed hop whose every type the catalog measured.
fn known_degree(
    catalog: &StatsCatalog,
    edge_type: Option<&[String]>,
    direction: RelationshipDirection,
) -> Option<f64> {
    let types = edge_type.filter(|types| !types.is_empty())?;
    if types.iter().any(|t| catalog.edge_type(t).is_none()) {
        return None;
    }
    Some(branch_factor(catalog, Some(types), direction))
}

/// Rows read by a walk: `start` rows, then each hop multiplies by its degree.
fn walk_cost<'h>(
    catalog: &StatsCatalog,
    start: f64,
    hops: impl Iterator<Item = (Option<&'h [String]>, RelationshipDirection)>,
) -> Option<f64> {
    let mut rows = start;
    let mut cost = start;
    for (edge_type, direction) in hops {
        rows *= known_degree(catalog, edge_type, direction)?;
        cost += rows;
    }
    Some(cost)
}

/// The scanned side of the cross product: a bare `NodeScan` of `root`, or a
/// filter on that alias alone over one. Returns the scan's label, the
/// filter the walk from the bound end must apply to `root` (the written
/// filter and, as exact expressions, the storage predicates pushdown folded
/// into the scan), and the fraction of the label those storage predicates
/// keep.
fn scan_side<'p>(
    side: &'p LogicalPlan,
    root: &str,
    catalog: &StatsCatalog,
) -> Option<(&'p Option<String>, Option<Expression>, f64)> {
    let (scan, filter) = match side {
        LogicalPlan::Filter { input, predicate } => (input.as_ref(), Some(predicate)),
        other => (other, None),
    };
    let LogicalPlan::NodeScan {
        label,
        alias,
        predicates,
        ..
    } = scan
    else {
        return None;
    };
    if alias != root {
        return None;
    }
    if filter.is_some_and(|f| super::expression_aliases(f).iter().any(|a| a != root)) {
        return None;
    }
    if predicates.is_empty() {
        return Some((label, filter.cloned(), 1.0));
    }
    if !scan_predicates_enabled() {
        return None;
    }
    let span = filter
        .map(|f| f.span)
        .unwrap_or_else(|| crate::parser::SourceSpan::point(0));
    let mut terms = predicates
        .iter()
        .map(|p| scan_predicate_expression(p, root, span))
        .collect::<Option<Vec<Expression>>>()?;
    terms.extend(filter.cloned());
    let scanned = match label {
        Some(label) => catalog.label(label).map(|stats| stats.node_count as f64)?,
        None => catalog.total_nodes() as f64,
    };
    let kept = crate::cost::estimate(scan, catalog).rows;
    let fraction = if scanned > 0.0 {
        (kept / scanned).clamp(0.0, 1.0)
    } else {
        1.0
    };
    Some((label, and_chain(terms), fraction))
}

thread_local! {
    static SCAN_PREDICATES_TEST_SWITCH: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Override `NAMIDB_ANCHOR_SCAN_PREDICATES` on the CURRENT thread (`None`
/// restores the process setting). For tests.
pub fn set_scan_predicates_for_tests(on: Option<bool>) {
    SCAN_PREDICATES_TEST_SWITCH.with(|cell| cell.set(on));
}

/// Whether a scanned first node with storage predicates may still start the
/// walk from the bound end (`NAMIDB_ANCHOR_SCAN_PREDICATES`, on by default).
fn scan_predicates_enabled() -> bool {
    static PROCESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    SCAN_PREDICATES_TEST_SWITCH
        .with(std::cell::Cell::get)
        .unwrap_or_else(|| {
            *PROCESS.get_or_init(|| {
                std::env::var("NAMIDB_ANCHOR_SCAN_PREDICATES")
                    .map(|raw| {
                        !matches!(
                            raw.trim().to_ascii_lowercase().as_str(),
                            "0" | "false" | "off" | "no"
                        )
                    })
                    .unwrap_or(true)
            })
        })
}

/// The expression a storage predicate was folded from
/// ([`super::parquet_pushdown::try_into_scan_predicate`] takes
/// `alias.column <op> literal`, `IS [NOT] NULL` and `IN [literals]` with
/// integer, float, string and boolean literals), so the filter reads the
/// same rows the scan kept. `None` for any value that fold never produces.
fn scan_predicate_expression(
    predicate: &namidb_storage::sst::predicates::ScanPredicate,
    alias: &str,
    span: crate::parser::SourceSpan,
) -> Option<Expression> {
    use crate::parser::ast::{BinaryOp, ExpressionKind, Identifier, Literal, PropertyAccess};
    use namidb_storage::sst::predicates::ScanPredicate as P;
    use namidb_storage::sst::stats::StatScalar as S;
    let expression = |kind| Expression { kind, span };
    let property = |column: &str| {
        expression(ExpressionKind::Property(Box::new(PropertyAccess {
            target: expression(ExpressionKind::Variable(Identifier::new(
                alias.to_string(),
                span,
            ))),
            key: Identifier::new(column.to_string(), span),
            span,
        })))
    };
    let literal = |value: &S| -> Option<Expression> {
        let literal = match value {
            S::Int64(n) => Literal::Integer(*n),
            S::Float64(f) => Literal::Float(*f),
            S::Utf8(text) => Literal::String(text.clone()),
            S::Bool(b) => Literal::Boolean(*b),
            _ => return None,
        };
        Some(expression(ExpressionKind::Literal(literal)))
    };
    let compare = |op, column: &str, value: &S| -> Option<Expression> {
        Some(expression(ExpressionKind::Binary {
            op,
            left: Box::new(property(column)),
            right: Box::new(literal(value)?),
        }))
    };
    match predicate {
        P::Eq { column, value } => compare(BinaryOp::Eq, column, value),
        P::Lt { column, value } => compare(BinaryOp::Lt, column, value),
        P::LtEq { column, value } => compare(BinaryOp::Le, column, value),
        P::Gt { column, value } => compare(BinaryOp::Gt, column, value),
        P::GtEq { column, value } => compare(BinaryOp::Ge, column, value),
        P::IsNull { column } | P::IsNotNull { column } => {
            Some(expression(ExpressionKind::IsNull {
                expr: Box::new(property(column)),
                negated: matches!(predicate, P::IsNotNull { .. }),
            }))
        }
        P::In { column, values } => Some(expression(ExpressionKind::In {
            item: Box::new(property(column)),
            list: Box::new(expression(ExpressionKind::List(
                values.iter().map(literal).collect::<Option<Vec<_>>>()?,
            ))),
        })),
    }
}

fn start_chain_from_bound_end(plan: &LogicalPlan, catalog: &StatsCatalog) -> Option<LogicalPlan> {
    // The closing hop, then the chain below it down to the cross product.
    let (last, mut below) = plain_hop(plan, true)?;
    let mut hops: Vec<Hop<'_>> = vec![last];
    let mut filters: Vec<&Expression> = Vec::new();
    let (left, right) = loop {
        match below {
            LogicalPlan::Filter { input, predicate } => {
                filters.push(predicate);
                below = input.as_ref();
            }
            LogicalPlan::CrossProduct { left, right } => break (left.as_ref(), right.as_ref()),
            other => {
                let (hop, input) = plain_hop(other, false)?;
                hops.push(hop);
                below = input;
            }
        }
    };
    // Two hops at least: one is `apply_bound_endpoint_start`'s.
    if hops.len() < 2 {
        return None;
    }
    // Bottom-up order from here: hops[0] leaves the scanned root.
    hops.reverse();
    filters.reverse();
    // A straight chain: each hop leaves the node the previous one reached.
    for pair in hops.windows(2) {
        if pair[1].source != pair[0].target_alias {
            return None;
        }
    }
    let root = hops[0].source;
    let closing = &hops[hops.len() - 1];
    let bound_alias = closing.target_alias;
    let (bound, (scan_label, scan_filter, scan_kept)) = match (
        scan_side(right, root, catalog),
        scan_side(left, root, catalog),
    ) {
        (Some(scan), _) => (left, scan),
        (None, Some(scan)) => (right, scan),
        (None, None) => return None,
    };
    let produced = super::produced_aliases(bound);
    if !produced.contains(bound_alias) || produced.contains(root) {
        return None;
    }
    // Every node and relationship the chain binds is new to the bound side
    // (the closing hop's target is the one exception: it is the bound node).
    let mut chain_nodes: BTreeSet<&String> = BTreeSet::new();
    chain_nodes.insert(root);
    for hop in &hops[..hops.len() - 1] {
        if produced.contains(hop.target_alias) || !chain_nodes.insert(hop.target_alias) {
            return None;
        }
    }
    if chain_nodes.contains(bound_alias) {
        return None;
    }
    let chain_rels: BTreeSet<&String> = hops.iter().filter_map(|h| h.rel_alias.as_ref()).collect();
    if chain_rels
        .iter()
        .any(|r| produced.contains(*r) || chain_nodes.contains(*r))
        || chain_rels.len() != hops.iter().filter(|h| h.rel_alias.is_some()).count()
    {
        return None;
    }
    // Uniqueness partners are chain relationships or the bound side's.
    if hops.iter().any(|h| {
        h.unique_rels
            .iter()
            .any(|r| !chain_rels.contains(r) && !produced.contains(r))
    }) {
        return None;
    }
    // Reversed, every hop comes after the ones that followed it: an unnamed
    // hop that listed an earlier chain relationship cannot be checked then.
    if hops
        .iter()
        .any(|h| h.rel_alias.is_none() && h.unique_rels.iter().any(|r| chain_rels.contains(r)))
    {
        return None;
    }
    // Cost, per bound row: the walk from the scan reads the label and every
    // hop forward; the walk from the bound node reads the hops reversed.
    let scan_rows = match scan_label {
        Some(label) => catalog.label(label).map(|stats| stats.node_count as f64)?,
        None => match catalog.total_nodes() {
            0 => return None,
            total => total as f64,
        },
    };
    // The scan reads the whole label; the walk from it starts on the rows
    // its storage predicates keep.
    let forward = scan_rows * (1.0 - scan_kept)
        + walk_cost(
            catalog,
            scan_rows * scan_kept,
            hops.iter().map(|h| (h.edge_type.as_deref(), h.direction)),
        )?;
    let reversed = walk_cost(
        catalog,
        1.0,
        hops.iter()
            .rev()
            .map(|h| (h.edge_type.as_deref(), invert(h.direction))),
    )?;
    if reversed > forward {
        return None;
    }

    // The bound node's labels were the closing hop's target check.
    let span = filters
        .first()
        .map(|f| f.span)
        .unwrap_or_else(|| crate::parser::SourceSpan::point(0));
    let bound_labels: Vec<Expression> = closing
        .target_labels
        .iter()
        .map(|l| crate::plan::lower::build_label_eq(bound_alias, l, span))
        .collect();
    let mut rebuilt = match and_chain(bound_labels) {
        Some(predicate) => LogicalPlan::Filter {
            input: Box::new(bound.clone()),
            predicate,
        },
        None => bound.clone(),
    };
    // Walk back: hop i now reaches its own source, whose labels the hop
    // before it (or the scan) checked.
    let labels_of_source = |i: usize| -> Vec<String> {
        if i == 0 {
            scan_label.iter().cloned().collect()
        } else {
            hops[i - 1].target_labels.clone()
        }
    };
    let new_order: Vec<usize> = (0..hops.len()).rev().collect();
    for (position, &i) in new_order.iter().enumerate() {
        let hop = &hops[i];
        let mut unique_rels: Vec<String> = hop
            .unique_rels
            .iter()
            .filter(|r| produced.contains(*r))
            .cloned()
            .collect();
        unique_rels.extend(new_order[..position].iter().filter_map(|&earlier| {
            let earlier = &hops[earlier];
            let name = earlier.rel_alias.as_ref()?;
            let paired = hop.unique_rels.contains(name)
                || hop
                    .rel_alias
                    .as_ref()
                    .is_some_and(|mine| earlier.unique_rels.contains(mine));
            paired.then(|| name.clone())
        }));
        rebuilt = LogicalPlan::Expand {
            input: Box::new(rebuilt),
            source: hop.target_alias.clone(),
            edge_type: hop.edge_type.clone(),
            direction: invert(hop.direction),
            rel_alias: hop.rel_alias.clone(),
            target_alias: hop.source.clone(),
            target_labels: labels_of_source(i),
            length: None,
            optional: false,
            back_reference: false,
            shortest: ShortestMode::None,
            path_binding: None,
            unique_rels,
        };
    }
    let mut on_top: Vec<Expression> = Vec::new();
    if let Some(predicate) = scan_filter {
        on_top.push(predicate.clone());
    }
    on_top.extend(filters.into_iter().cloned());
    Some(match and_chain(on_top) {
        Some(predicate) => LogicalPlan::Filter {
            input: Box::new(rebuilt),
            predicate,
        },
        None => rebuilt,
    })
}

/// The chain below a closing point: plain hops and filters down to a cross
/// product, bottom-up. `None` when anything else is in the way.
struct Chain<'p> {
    hops: Vec<Hop<'p>>,
    filters: Vec<&'p Expression>,
    left: &'p LogicalPlan,
    right: &'p LogicalPlan,
}

fn chain_below(mut below: &LogicalPlan) -> Option<Chain<'_>> {
    let mut hops: Vec<Hop<'_>> = Vec::new();
    let mut filters: Vec<&Expression> = Vec::new();
    let (left, right) = loop {
        match below {
            LogicalPlan::Filter { input, predicate } => {
                filters.push(predicate);
                below = input.as_ref();
            }
            LogicalPlan::CrossProduct { left, right } => break (left.as_ref(), right.as_ref()),
            other => {
                let (hop, input) = plain_hop(other, false)?;
                hops.push(hop);
                below = input;
            }
        }
    };
    hops.reverse();
    filters.reverse();
    Some(Chain {
        hops,
        filters,
        left,
        right,
    })
}

/// Average length of the list `name` holds, when the bound side builds it
/// with `collect()`: the rows the aggregate reads over the groups it makes.
fn collected_list_len(plan: &LogicalPlan, name: &str, catalog: &StatsCatalog) -> Option<f64> {
    use crate::parser::ast::ExpressionKind;
    use crate::plan::logical::AggregateExpr;
    if let LogicalPlan::Project { input, items, .. } = plan {
        if let Some(item) = items.iter().find(|item| item.alias == name) {
            let ExpressionKind::Variable(inner) = &item.expression.kind else {
                return None;
            };
            if let LogicalPlan::Aggregate {
                input: agg_input,
                aggregations,
                ..
            } = input.as_ref()
            {
                let collects = aggregations.iter().any(|(alias, agg)| {
                    alias == &inner.name && matches!(agg, AggregateExpr::Collect { .. })
                });
                if !collects {
                    return None;
                }
                let read = crate::cost::estimate(agg_input, catalog).rows;
                let groups = crate::cost::estimate(input, catalog).rows.max(1.0);
                return Some((read / groups).max(1.0));
            }
            return collected_list_len(input, &inner.name, catalog);
        }
    }
    plan.children()
        .into_iter()
        .find_map(|child| collected_list_len(child, name, catalog))
}

/// `MATCH ... WITH collect(f) AS fs MATCH (q:L)-[:R]-(z) WHERE z IN fs`
/// crosses every bound row with a scan of `L` and walks every scanned node,
/// keeping the walks that end on an element of the list. Walking back from
/// each distinct node of the list reads the same rows: unwind the list's
/// distinct elements as the chain's last node (nulls, non-nodes and nodes
/// without its labels dropped), walk the chain reversed to the scanned
/// node, and keep the filter's other conjuncts on top. Rows are those of the
/// left-to-right plan: each matching walk ends on one list element, met
/// once whatever the element's multiplicity in the list. Taken only when
/// the list is a `collect()` of the bound side and statistics price the
/// walk from its average length no higher than the walk from the scan.
fn start_chain_from_in_list(plan: &LogicalPlan, catalog: &StatsCatalog) -> Option<LogicalPlan> {
    use crate::parser::ast::{ExpressionKind, Identifier, QualifiedName};
    let LogicalPlan::Filter { input, predicate } = plan else {
        return None;
    };
    let chain = chain_below(input)?;
    let hops = &chain.hops;
    let last = hops.last()?;
    for pair in hops.windows(2) {
        if pair[1].source != pair[0].target_alias {
            return None;
        }
    }
    let end = last.target_alias;
    let root = hops[0].source;
    // `end IN <list variable>` among the filter's conjuncts.
    let mut terms = super::split_and_terms(predicate);
    let (position, list_name) = terms.iter().enumerate().find_map(|(position, term)| {
        let ExpressionKind::In { item, list } = &term.kind else {
            return None;
        };
        match (&item.kind, &list.kind) {
            (ExpressionKind::Variable(i), ExpressionKind::Variable(l)) if &i.name == end => {
                Some((position, l.name.clone()))
            }
            _ => None,
        }
    })?;
    // Every walk now ends on an element of the list, so `end IN list` holds
    // on every row: dropped (it re-read the whole list per row).
    terms.remove(position);
    let (bound, (scan_label, scan_filter, scan_kept)) = match (
        scan_side(chain.right, root, catalog),
        scan_side(chain.left, root, catalog),
    ) {
        (Some(scan), _) => (chain.left, scan),
        (None, Some(scan)) => (chain.right, scan),
        (None, None) => return None,
    };
    let produced = super::produced_aliases(bound);
    if !produced.contains(&list_name) || produced.contains(root) {
        return None;
    }
    let mut chain_nodes: BTreeSet<&String> = BTreeSet::new();
    chain_nodes.insert(root);
    for hop in hops.iter() {
        if produced.contains(hop.target_alias) || !chain_nodes.insert(hop.target_alias) {
            return None;
        }
    }
    let chain_rels: BTreeSet<&String> = hops.iter().filter_map(|h| h.rel_alias.as_ref()).collect();
    if chain_rels
        .iter()
        .any(|r| produced.contains(*r) || chain_nodes.contains(*r))
        || chain_rels.len() != hops.iter().filter(|h| h.rel_alias.is_some()).count()
        || chain_nodes.contains(&list_name)
        || chain_rels.contains(&list_name)
    {
        return None;
    }
    if hops.iter().any(|h| {
        h.unique_rels
            .iter()
            .any(|r| !chain_rels.contains(r) && !produced.contains(r))
    }) || hops
        .iter()
        .any(|h| h.rel_alias.is_none() && h.unique_rels.iter().any(|r| chain_rels.contains(r)))
    {
        return None;
    }
    // Cost per bound row.
    let list_len = collected_list_len(bound, &list_name, catalog)?;
    let scan_rows = match scan_label {
        Some(label) => catalog.label(label).map(|stats| stats.node_count as f64)?,
        None => match catalog.total_nodes() {
            0 => return None,
            total => total as f64,
        },
    };
    // The scan reads the whole label; the walk from it starts on the rows
    // its storage predicates keep.
    let forward = scan_rows * (1.0 - scan_kept)
        + walk_cost(
            catalog,
            scan_rows * scan_kept,
            hops.iter().map(|h| (h.edge_type.as_deref(), h.direction)),
        )?;
    let reversed = walk_cost(
        catalog,
        list_len,
        hops.iter()
            .rev()
            .map(|h| (h.edge_type.as_deref(), invert(h.direction))),
    )?;
    if reversed > forward {
        return None;
    }

    let span = predicate.span;
    let variable = |name: &str| Expression {
        span,
        kind: ExpressionKind::Variable(Identifier::new(name.to_string(), span)),
    };
    // The list's distinct elements, per bound row: a correlated
    // `UNWIND list AS end` deduplicated by a DISTINCT projection (hashed,
    // so a long list with repeats costs its length, not length x distinct).
    let unwound = LogicalPlan::Apply {
        input: Box::new(bound.clone()),
        subplan: Box::new(LogicalPlan::Project {
            input: Box::new(LogicalPlan::Unwind {
                input: Box::new(LogicalPlan::Argument {
                    bindings: vec![list_name.clone()],
                }),
                list: variable(&list_name),
                alias: end.clone(),
            }),
            items: vec![crate::plan::logical::ProjectionItem {
                expression: variable(end),
                alias: end.clone(),
            }],
            distinct: true,
            discard_input_bindings: true,
        }),
        optional: None,
    };
    // Only nodes walk: `labels(end) IS NOT NULL`, then the last hop's
    // label check on them.
    let mut checks = vec![Expression {
        span,
        kind: ExpressionKind::IsNull {
            expr: Box::new(Expression {
                span,
                kind: ExpressionKind::FunctionCall {
                    name: QualifiedName::single(Identifier::new("labels", span)),
                    args: vec![Expression {
                        span,
                        kind: ExpressionKind::Variable(Identifier::new(end.clone(), span)),
                    }],
                    distinct: false,
                },
            }),
            negated: true,
        },
    }];
    checks.extend(
        last.target_labels
            .iter()
            .map(|l| crate::plan::lower::build_label_eq(end, l, span)),
    );
    let mut rebuilt = LogicalPlan::Filter {
        input: Box::new(unwound),
        predicate: and_chain(checks)?,
    };
    let labels_of_source = |i: usize| -> Vec<String> {
        if i == 0 {
            scan_label.iter().cloned().collect()
        } else {
            hops[i - 1].target_labels.clone()
        }
    };
    let new_order: Vec<usize> = (0..hops.len()).rev().collect();
    for (position, &i) in new_order.iter().enumerate() {
        let hop = &hops[i];
        let mut unique_rels: Vec<String> = hop
            .unique_rels
            .iter()
            .filter(|r| produced.contains(*r))
            .cloned()
            .collect();
        unique_rels.extend(new_order[..position].iter().filter_map(|&earlier| {
            let earlier = &hops[earlier];
            let name = earlier.rel_alias.as_ref()?;
            let paired = hop.unique_rels.contains(name)
                || hop
                    .rel_alias
                    .as_ref()
                    .is_some_and(|mine| earlier.unique_rels.contains(mine));
            paired.then(|| name.clone())
        }));
        rebuilt = LogicalPlan::Expand {
            input: Box::new(rebuilt),
            source: hop.target_alias.clone(),
            edge_type: hop.edge_type.clone(),
            direction: invert(hop.direction),
            rel_alias: hop.rel_alias.clone(),
            target_alias: hop.source.clone(),
            target_labels: labels_of_source(i),
            length: None,
            optional: false,
            back_reference: false,
            shortest: ShortestMode::None,
            path_binding: None,
            unique_rels,
        };
    }
    let mut on_top: Vec<Expression> = Vec::new();
    if let Some(predicate) = scan_filter {
        on_top.push(predicate.clone());
    }
    on_top.extend(chain.filters.iter().map(|f| (*f).clone()));
    on_top.extend(terms);
    Some(match and_chain(on_top) {
        Some(predicate) => LogicalPlan::Filter {
            input: Box::new(rebuilt),
            predicate,
        },
        None => rebuilt,
    })
}

#[cfg(test)]
mod tests {
    use super::set_scan_predicates_for_tests;
    use crate::cost::{EdgeTypeStats, LabelStats, StatsCatalog};
    use crate::plan::explain;

    /// 10,000 persons, ~40 KNOWS each way, 100,000 posts with one creator.
    fn catalog() -> StatsCatalog {
        let mut cat = StatsCatalog::empty();
        for (name, count) in [("Person", 10_000), ("Post", 100_000), ("City", 50)] {
            cat.__test_insert_label(LabelStats {
                name: name.into(),
                node_count: count,
                properties: Default::default(),
            });
        }
        for (name, count, out, inn) in [
            ("KNOWS", 400_000, 40.0, 40.0),
            ("HAS_CREATOR", 100_000, 1.0, 10.0),
            ("LOCATED", 10_000, 1.0, 200.0),
        ] {
            cat.__test_insert_edge_type(EdgeTypeStats {
                name: name.into(),
                edge_count: count,
                avg_out_degree: out,
                max_out_degree: 1_000,
                avg_in_degree: inn,
                max_in_degree: 1_000,
                src_label: None,
                dst_label: None,
            });
        }
        cat
    }

    fn plan_of(q: &str) -> String {
        let parsed = crate::parse(q).unwrap();
        explain(&crate::plan(&parsed, &catalog()).unwrap())
    }

    #[test]
    fn a_two_hop_chain_into_a_bound_node_walks_from_it() {
        let p = plan_of(
            "MATCH (a:Person {id: $x}) WITH a \
             MATCH (p:Person)-[:KNOWS]-(q:Person)-[:KNOWS]-(a) RETURN p, q",
        );
        assert!(!p.contains("NodeScan label=Person alias=p"), "{p}");
        assert!(!p.contains("CrossProduct"), "{p}");
        assert!(
            p.contains("Expand source=a edge_type=KNOWS dir=-- rel="),
            "{p}"
        );
        assert!(p.contains("target=q:Person"), "{p}");
        assert!(
            p.contains("Expand source=q edge_type=KNOWS dir=-- rel="),
            "{p}"
        );
        assert!(p.contains("target=p:Person"), "{p}");
        assert!(!p.contains("back"), "{p}");
    }

    #[test]
    fn directions_labels_and_filters_survive_the_walk_back() {
        let p = plan_of(
            "MATCH (a:Person {id: $x}) WITH a \
             MATCH (m:Post)-[:HAS_CREATOR]->(q:Person)-[:KNOWS]->(a:Person) \
             WHERE m.len > q.age AND q.age < a.age RETURN m",
        );
        assert!(!p.contains("NodeScan label=Post"), "{p}");
        // a -> q inverted from q -[:KNOWS]-> a, q -> m from m -[:HAS_CREATOR]-> q.
        assert!(p.contains("Expand source=a edge_type=KNOWS dir=<-"), "{p}");
        assert!(
            p.contains("Expand source=q edge_type=HAS_CREATOR dir=<-"),
            "{p}"
        );
        assert!(p.contains("target=m:Post"), "{p}");
        assert!(p.contains("m.len"), "{p}");
        assert!(p.contains("q.age"), "{p}");
        // The bound node's label check stays.
        assert!(p.contains("__label_eq(a") || p.contains("a:Person"), "{p}");
    }

    #[test]
    fn relationship_uniqueness_is_relinked_to_the_new_order() {
        let parsed = crate::parse(
            "MATCH (a:Person {id: $x}) WITH a \
             MATCH (p:Person)-[r1:KNOWS]-(q:Person)-[r2:KNOWS]-(a) RETURN r1, r2",
        )
        .unwrap();
        let plan = crate::plan(&parsed, &catalog()).unwrap();
        // Walk the plan: the hop now binding r1 lists r2, which comes first.
        fn find(plan: &crate::plan::LogicalPlan, out: &mut Vec<(String, Vec<String>)>) {
            if let crate::plan::LogicalPlan::Expand {
                rel_alias: Some(r),
                unique_rels,
                ..
            } = plan
            {
                out.push((r.clone(), unique_rels.clone()));
            }
            for c in plan.children() {
                find(c, out);
            }
        }
        let mut hops = Vec::new();
        find(&plan, &mut hops);
        assert_eq!(
            hops,
            vec![
                ("r1".to_string(), vec!["r2".to_string()]),
                ("r2".to_string(), vec![]),
            ],
            "{}",
            explain(&plan)
        );
    }

    #[test]
    fn shapes_out_of_scope_keep_the_written_plan() {
        for q in [
            // OPTIONAL: padding belongs to the written side.
            "MATCH (a:Person {id: $x}) OPTIONAL MATCH (p:Person)-[:KNOWS]-(q:Person)-[:KNOWS]-(a) RETURN p",
            // Variable length.
            "MATCH (a:Person {id: $x}) WITH a MATCH (p:Person)-[:KNOWS*1..2]-(q:Person)-[:KNOWS]-(a) RETURN p",
        ] {
            let p = plan_of(q);
            assert!(
                p.contains("NodeScan label=Person alias=p") || p.contains("Argument"),
                "{q}\n{p}"
            );
        }
    }

    #[test]
    fn a_scan_with_storage_predicates_walks_back_and_filters() {
        let q = "MATCH (a:Person {id: $x}) WITH a \
                 MATCH (p:Person {age: 3})-[:KNOWS]-(q:Person)-[:KNOWS]-(a) \
                 WHERE p.name IN ['x', 'y'] AND p.score >= -2.5 AND p.nick IS NULL RETURN p";
        let p = plan_of(q);
        assert!(!p.contains("NodeScan label=Person alias=p"), "{p}");
        for term in [
            "(p.age = 3)",
            "p.name IN ['x', 'y']",
            "(p.score >= -2.5)",
            "p.nick IS NULL",
        ] {
            assert!(p.contains(term), "{term}\n{p}");
        }
        set_scan_predicates_for_tests(Some(false));
        let off = plan_of(q);
        set_scan_predicates_for_tests(None);
        assert!(off.contains("NodeScan label=Person alias=p"), "{off}");
    }

    #[test]
    fn a_walk_dearer_than_the_scan_keeps_the_scan() {
        // One `:City`, one `LOCATED` edge out of each node: the walk from the
        // scan reads three rows. The bound person is a hub (a million
        // incoming `LIVES` edges): the walk back from it reads two million.
        let mut cat = catalog();
        cat.__test_insert_label(LabelStats {
            name: "City".into(),
            node_count: 1,
            properties: Default::default(),
        });
        cat.__test_insert_edge_type(EdgeTypeStats {
            name: "LIVES".into(),
            edge_count: 1_000_000,
            avg_out_degree: 1.0,
            max_out_degree: 1,
            avg_in_degree: 1_000_000.0,
            max_in_degree: 1_000_000,
            src_label: None,
            dst_label: None,
        });
        let q = "MATCH (a:Person {id: $x}) WITH a \
                 MATCH (c:City)-[:LOCATED]->(q:Person)-[:LIVES]->(a) RETURN c";
        let parsed = crate::parse(q).unwrap();
        let p = explain(&crate::plan(&parsed, &cat).unwrap());
        assert!(p.contains("NodeScan label=City alias=c"), "{p}");
        // A large scanned label with ordinary degrees walks from `a`.
        let p = plan_of(
            "MATCH (a:Person {id: $x}) WITH a \
             MATCH (m:Post)-[:HAS_CREATOR]->(q:Person)-[:KNOWS]->(a) RETURN m",
        );
        assert!(!p.contains("NodeScan label=Post"), "{p}");
    }

    #[test]
    fn a_chain_ending_in_a_collected_list_walks_back_from_its_nodes() {
        let p = plan_of(
            "MATCH (a:Person)-[:KNOWS]-(f:Person) WHERE id(a) = $x WITH collect(f) AS fs \
             MATCH (m:Post)-[:HAS_CREATOR]->(z) WHERE z IN fs RETURN m",
        );
        assert!(!p.contains("NodeScan label=Post"), "{p}");
        assert!(!p.contains("CrossProduct"), "{p}");
        assert!(p.contains("Unwind list=fs alias=z"), "{p}");
        assert!(p.contains("ProjectDistinct [z=z]"), "{p}");
        assert!(p.contains("labels(z) IS NOT NULL"), "{p}");
        assert!(
            p.contains("Expand source=z edge_type=HAS_CREATOR dir=<-"),
            "{p}"
        );
        assert!(p.contains("target=m:Post"), "{p}");
        // Every row's `z` comes from `fs`: the membership test is gone.
        assert!(!p.contains("z IN fs"), "{p}");
    }

    #[test]
    fn an_in_list_that_is_not_a_collect_keeps_the_scan() {
        for q in [
            "MATCH (m:Post)-[:HAS_CREATOR]->(z) WHERE z IN $people RETURN m",
            "MATCH (a:Person)-[:KNOWS]-(f:Person) WHERE id(a) = $x WITH collect(f) + [a] AS fs \
             MATCH (m:Post)-[:HAS_CREATOR]->(z) WHERE z IN fs RETURN m",
            "MATCH (a:Person)-[:KNOWS]-(f:Person) WHERE id(a) = $x WITH collect(f) AS fs \
             OPTIONAL MATCH (m:Post)-[:HAS_CREATOR]->(z) WHERE z IN fs RETURN m",
        ] {
            let p = plan_of(q);
            assert!(!p.contains("Unwind list=fs"), "{q}\n{p}");
        }
    }
}

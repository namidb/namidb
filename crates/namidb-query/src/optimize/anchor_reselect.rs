//! Anchor a pattern at its most selective node, wherever it is written
//! (3.6).
//!
//! Lowering starts every pattern at its first node and expands left to
//! right. [`super::anchor_inversion`] re-anchors a straight chain whose
//! first node is a bare label scan at a pinned later node. Two common shapes
//! stayed on the first node and scanned its whole label:
//!
//! - **The first node is filtered.** `MATCH (p:Person)-[:R]->(i:Identifier
//!   {uid: $x}) WHERE p.active` (or `(p:Person {kind: 'k'})`): a unique key
//!   on `i` is at most one row, and the scan of `Person` reads every person
//!   whatever its filter, so the key is the cheaper start. The same holds
//!   when the first node is itself a non-unique posting lookup and the later
//!   node is a unique key or an id.
//! - **The pattern branches.** `MATCH (p:Person)-[:S]->(c:City),
//!   (p)-[:R]->(i:Identifier {uid: $x})`: the hop to `i` does not continue
//!   the hop to `c`, so the chain walk stopped.
//!
//! The rewrite treats the operators under the pinning `Filter` as a pattern
//! tree rooted at the scan: it starts at the pinned node (`NodeById` for an
//! id, `NodeByPropertyValue` for a unique or indexed key), walks the path
//! from the pinned node back to the root with every hop inverted, then
//! re-applies the remaining hops in their original order and the filters
//! (the root's own predicates included) on top, where pushdown sinks them
//! again. Each node keeps its label check on the hop that now reaches it,
//! relationship uniqueness is re-linked to the new hop order, and the row
//! bindings are unchanged (a relationship value carries its stored
//! endpoints whatever the traversal direction), so the rows are exactly
//! those of the left-to-right plan.
//!
//! The candidates are ranked id, unique key, posting; a posting anchors
//! only when statistics prove its label no larger than the root's, the root
//! is not itself a posting, and every anchor must pass the same hub check
//! as id anchors ([`super::anchor_choice::id_anchor_wins`]). Out of scope,
//! as in `anchor_inversion`: OPTIONAL, shortest-path and path-bound
//! patterns, a variable-length hop on the inverted path unless it is the
//! only hop and unnamed, and multi-label pinned nodes.
//! `NAMIDB_ANCHOR_SELECTIVITY=0` turns the pass off.

use std::collections::{BTreeMap, BTreeSet};

use crate::cost::StatsCatalog;
use crate::parser::ast::{BinaryOp, Expression, ExpressionKind, Identifier, PropertyAccess};
use crate::parser::RelationshipDirection;
use crate::plan::{LogicalPlan, ShortestMode};

use super::anchor_choice::{id_anchor_wins, id_rows, invert, CostHop};
use super::and_chain;
use super::unique_lookup::{extract_indexed_conjunct, extract_node_id_conjunct, id_seek};

pub fn apply_anchor_reselect(mut plan: LogicalPlan, catalog: &StatsCatalog) -> LogicalPlan {
    if !crate::exec::plan_routes::enabled(crate::exec::plan_routes::Route::AnchorSelectivity) {
        return plan;
    }
    visit(&mut plan, catalog);
    plan
}

fn visit(plan: &mut LogicalPlan, catalog: &StatsCatalog) {
    let rewritten = sink_and_reselect(plan, catalog).or_else(|| try_reselect(plan, catalog));
    if let Some(rewritten) = rewritten {
        crate::exec::plan_routes::record_anchor_reselected();
        *plan = rewritten;
    }
    for child in plan.children_mut() {
        visit(child, catalog);
    }
}

/// One `Expand` of the pattern tree, by reference into the plan.
#[derive(Clone, Copy)]
struct Hop<'p> {
    source: &'p String,
    edge_type: &'p Option<Vec<String>>,
    direction: RelationshipDirection,
    rel_alias: &'p Option<String>,
    target_alias: &'p String,
    target_labels: &'p Vec<String>,
    length: &'p Option<crate::parser::RelationshipLength>,
    back_reference: bool,
    unique_rels: &'p Vec<String>,
}

/// An operator of the pattern tree above its root, bottom-up order.
enum Op<'p> {
    Hop(Hop<'p>),
    Filter(&'p Expression),
}

/// The scan (or posting lookup) the pattern tree starts at.
struct Root {
    alias: String,
    labels: Vec<String>,
    /// The root's own predicates as a filter: pushed scan predicates, or the
    /// posting lookup's equality.
    predicate: Option<Expression>,
    posting: bool,
    /// Rows the root produces when the catalog knows (label size for a
    /// scan, expected posting size for a posting).
    rows: Option<u64>,
}

enum AnchorKind {
    Id(super::unique_lookup::IdSeek),
    Property(super::unique_lookup::IndexedConjunct),
}

struct Choice {
    /// Index (bottom-up) of the hop that binds the pinned node.
    hop: usize,
    /// 0 id, 1 unique, 2 posting.
    rank: u8,
    kind: AnchorKind,
}

fn try_reselect(plan: &LogicalPlan, catalog: &StatsCatalog) -> Option<LogicalPlan> {
    let LogicalPlan::Filter { input, predicate } = plan else {
        return None;
    };
    // Collect the tree top-down, then flip to bottom-up.
    let mut ops: Vec<Op<'_>> = Vec::new();
    let mut cursor = input.as_ref();
    let leaf = loop {
        match cursor {
            LogicalPlan::Expand {
                input,
                source,
                edge_type,
                direction,
                rel_alias,
                target_alias,
                target_labels,
                length,
                optional,
                back_reference,
                shortest,
                path_binding,
                unique_rels,
            } => {
                if *optional || !matches!(shortest, ShortestMode::None) || path_binding.is_some() {
                    return None;
                }
                ops.push(Op::Hop(Hop {
                    source,
                    edge_type,
                    direction: *direction,
                    rel_alias,
                    target_alias,
                    target_labels,
                    length,
                    back_reference: *back_reference,
                    unique_rels,
                }));
                cursor = input;
            }
            LogicalPlan::Filter { input, predicate } => {
                ops.push(Op::Filter(predicate));
                cursor = input;
            }
            other => break other,
        }
    };
    ops.reverse();
    let hops: Vec<(usize, Hop<'_>)> = ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| match op {
            Op::Hop(hop) => Some((i, *hop)),
            Op::Filter(_) => None,
        })
        .collect();
    if hops.is_empty() {
        return None;
    }
    // The root is the scan the tree starts at, or the fresh scan on the
    // right of a cross product with an earlier pattern (a later pattern of
    // a comma-separated MATCH): the earlier pattern then stays on the left
    // of the product, under the re-anchored hops.
    let (root, earlier) = match leaf {
        LogicalPlan::CrossProduct { left, right } => (root_of(right, catalog)?, Some(left)),
        other => (root_of(other, catalog)?, None),
    };
    let earlier_aliases: BTreeSet<String> = earlier
        .map(|left| super::produced_aliases(left))
        .unwrap_or_default();
    if earlier_aliases.contains(&root.alias) {
        return None;
    }
    // Relationship uniqueness must stay among the tree's own hops (or the
    // earlier pattern's, which stay bound before every hop).
    let tree_rels: BTreeSet<&String> = hops
        .iter()
        .filter_map(|(_, h)| h.rel_alias.as_ref())
        .collect();
    if hops.iter().any(|(_, h)| {
        h.unique_rels
            .iter()
            .any(|r| !tree_rels.contains(r) && !earlier_aliases.contains(r))
    }) {
        return None;
    }
    // Hops must start inside the tree (back-references may close on the
    // earlier pattern: they only test an edge between bound nodes).
    if hops.iter().any(|(_, h)| earlier_aliases.contains(h.source)) {
        return None;
    }
    // Which hop binds each node (back-references bind nothing new).
    let mut producer: BTreeMap<&String, usize> = BTreeMap::new();
    for (i, hop) in &hops {
        if !hop.back_reference {
            producer.insert(hop.target_alias, *i);
        }
    }
    let choice = choose_anchor(predicate, &ops, &producer, &root, catalog)?;
    let path = path_to_root(choice.hop, &ops, &producer, &root)?;
    let pinned = hop_at(&ops, choice.hop);
    let (anchor, residual) = match choice.kind {
        AnchorKind::Id(seek) => id_seek(
            pinned.target_labels.first().cloned(),
            pinned.target_alias,
            seek,
            LogicalPlan::Empty,
        ),
        AnchorKind::Property(indexed) => (
            LogicalPlan::NodeByPropertyValue {
                input: Box::new(LogicalPlan::Empty),
                label: indexed.label,
                alias: pinned.target_alias.clone(),
                property: indexed.property,
                value: indexed.value,
                multi: indexed.multi,
            },
            indexed.residual,
        ),
    };
    // New hop order: the path from the pinned node back to the root, each
    // hop inverted, then every other hop in its original order.
    let on_path: BTreeSet<usize> = path.iter().copied().collect();
    let mut order: Vec<(usize, bool)> = path.iter().map(|&i| (i, true)).collect();
    order.extend(
        hops.iter()
            .filter(|(i, _)| !on_path.contains(i))
            .map(|(i, _)| (*i, false)),
    );
    // A hop without a relationship name (an unnamed variable-length hop
    // paired with an earlier hop of its MATCH) cannot be named by the hops
    // placed after it, so its uniqueness only holds while every tree
    // relationship it lists stays bound before it. Otherwise keep the
    // left-to-right plan (rows equal to 3.5.5's).
    let mut bound_rels: BTreeSet<&String> = BTreeSet::new();
    for &(index, _) in &order {
        let hop = hop_at(&ops, index);
        match hop.rel_alias {
            Some(name) => {
                bound_rels.insert(name);
            }
            None => {
                if hop
                    .unique_rels
                    .iter()
                    .any(|r| tree_rels.contains(r) && !bound_rels.contains(r))
                {
                    return None;
                }
            }
        }
    }
    let labels_of = |alias: &String| -> Vec<String> {
        if *alias == root.alias {
            return root.labels.clone();
        }
        producer
            .get(alias)
            .map(|&i| hop_at(&ops, i).target_labels.clone())
            .unwrap_or_default()
    };
    let mut rebuilt = match earlier {
        Some(left) => LogicalPlan::CrossProduct {
            left: left.clone(),
            right: Box::new(anchor),
        },
        None => anchor,
    };
    for (position, &(index, inverted)) in order.iter().enumerate() {
        let hop = hop_at(&ops, index);
        // Uniqueness: the earlier pattern's relationships it named, then
        // the paired relationships of the hops now before it.
        let mut unique_rels: Vec<String> = hop
            .unique_rels
            .iter()
            .filter(|r| earlier_aliases.contains(*r))
            .cloned()
            .collect();
        unique_rels.extend(order[..position].iter().filter_map(|&(earlier, _)| {
            let earlier = hop_at(&ops, earlier);
            let name = earlier.rel_alias.as_ref()?;
            let paired = hop.unique_rels.contains(name)
                || hop
                    .rel_alias
                    .as_ref()
                    .is_some_and(|mine| earlier.unique_rels.contains(mine));
            paired.then(|| name.clone())
        }));
        let (source, target, direction, target_labels, back_reference) = if inverted {
            (
                hop.target_alias.clone(),
                hop.source.clone(),
                invert(hop.direction),
                labels_of(hop.source),
                false,
            )
        } else {
            (
                hop.source.clone(),
                hop.target_alias.clone(),
                hop.direction,
                hop.target_labels.clone(),
                hop.back_reference,
            )
        };
        rebuilt = LogicalPlan::Expand {
            input: Box::new(rebuilt),
            source,
            edge_type: hop.edge_type.clone(),
            direction,
            rel_alias: hop.rel_alias.clone(),
            target_alias: target,
            target_labels,
            length: hop.length.clone(),
            optional: false,
            back_reference,
            shortest: ShortestMode::None,
            path_binding: None,
            unique_rels,
        };
    }
    let mut filters: Vec<Expression> = Vec::new();
    if let Some(root_predicate) = root.predicate {
        filters.push(root_predicate);
    }
    for op in &ops {
        if let Op::Filter(predicate) = op {
            filters.push((*predicate).clone());
        }
    }
    if let Some(residual) = residual {
        filters.push(residual);
    }
    for predicate in filters {
        rebuilt = LogicalPlan::Filter {
            input: Box::new(rebuilt),
            predicate,
        };
    }
    Some(rebuilt)
}

/// A later pattern of a comma-separated MATCH (`MATCH (a)-[:R]->(b),
/// (p:Person)-[:S]->(i:Identifier {uid: $x})`) lowers to hops over the cross
/// product of the earlier patterns and its first node, so the tree walk ends
/// at the `CrossProduct`. When the pinning filter and every operator under
/// it read only one side of the product (and no relationship uniqueness
/// ties them to the other), they move into that side, which re-anchors
/// there; the rows are the same product.
fn sink_and_reselect(plan: &LogicalPlan, catalog: &StatsCatalog) -> Option<LogicalPlan> {
    if !matches!(plan, LogicalPlan::Filter { .. }) {
        return None;
    }
    let mut ops: Vec<&LogicalPlan> = Vec::new();
    let mut cursor = plan;
    let (left, right) = loop {
        match cursor {
            LogicalPlan::Expand { input, .. } | LogicalPlan::Filter { input, .. } => {
                ops.push(cursor);
                cursor = input;
            }
            LogicalPlan::CrossProduct { left, right } => break (left, right),
            _ => return None,
        }
    };
    if !ops
        .iter()
        .any(|op| matches!(op, LogicalPlan::Expand { .. }))
    {
        return None;
    }
    for sink_right in [true, false] {
        let side = if sink_right { right } else { left };
        let mut bound = super::produced_aliases(side);
        let mut fits = true;
        for op in ops.iter().rev() {
            match op {
                LogicalPlan::Expand {
                    source,
                    rel_alias,
                    target_alias,
                    back_reference,
                    unique_rels,
                    ..
                } => {
                    if !bound.contains(source)
                        || unique_rels.iter().any(|r| !bound.contains(r))
                        || (*back_reference && !bound.contains(target_alias))
                    {
                        fits = false;
                        break;
                    }
                    bound.insert(target_alias.clone());
                    if let Some(rel) = rel_alias {
                        bound.insert(rel.clone());
                    }
                }
                LogicalPlan::Filter { predicate, .. } => {
                    if !super::expression_aliases(predicate).is_subset(&bound) {
                        fits = false;
                        break;
                    }
                }
                _ => unreachable!("only Expand and Filter are collected"),
            }
        }
        if !fits {
            continue;
        }
        let mut sunk = side.as_ref().clone();
        for op in ops.iter().rev() {
            let mut op = (*op).clone();
            match &mut op {
                LogicalPlan::Expand { input, .. } | LogicalPlan::Filter { input, .. } => {
                    **input = sunk;
                }
                _ => unreachable!("only Expand and Filter are collected"),
            }
            sunk = op;
        }
        let reselected = try_reselect(&sunk, catalog)?;
        let (left, right) = if sink_right {
            (left.as_ref().clone(), reselected)
        } else {
            (reselected, right.as_ref().clone())
        };
        return Some(LogicalPlan::CrossProduct {
            left: Box::new(left),
            right: Box::new(right),
        });
    }
    None
}

fn hop_at<'p>(ops: &[Op<'p>], index: usize) -> Hop<'p> {
    match &ops[index] {
        Op::Hop(hop) => *hop,
        Op::Filter(_) => unreachable!("hop indexes only name hops"),
    }
}

/// The pattern tree's root: a label scan (its pushed predicates become a
/// filter), or a posting lookup with no input.
fn root_of(leaf: &LogicalPlan, catalog: &StatsCatalog) -> Option<Root> {
    match leaf {
        LogicalPlan::NodeScan {
            label,
            alias,
            predicates,
            ..
        } => {
            let pushed: Vec<Expression> = predicates
                .iter()
                .map(|p| crate::cost::selectivity::scan_predicate_to_expression(p, alias))
                .collect();
            let rows = match label {
                Some(label) => catalog.label(label).map(|stats| stats.node_count),
                None => Some(catalog.total_nodes()).filter(|n| *n > 0),
            };
            Some(Root {
                alias: alias.clone(),
                labels: label.iter().cloned().collect(),
                predicate: and_chain(pushed),
                posting: false,
                rows,
            })
        }
        LogicalPlan::NodeByPropertyValue {
            input,
            label,
            alias,
            property,
            value,
            multi: true,
        } if matches!(input.as_ref(), LogicalPlan::Empty) => {
            let span = value.span;
            let target = Expression {
                span,
                kind: ExpressionKind::Variable(Identifier::new(alias.clone(), span)),
            };
            let equality = Expression {
                span,
                kind: ExpressionKind::Binary {
                    op: BinaryOp::Eq,
                    left: Box::new(Expression {
                        span,
                        kind: ExpressionKind::Property(Box::new(PropertyAccess {
                            target,
                            key: Identifier::new(property.clone(), span),
                            span,
                        })),
                    }),
                    right: Box::new(value.clone()),
                },
            };
            let rows = (!label.is_empty())
                .then(|| catalog.label(label))
                .flatten()
                .and_then(|stats| {
                    let ndv = stats.properties.get(property)?.ndv.filter(|n| *n > 0)?;
                    Some((stats.node_count / ndv).max(1))
                });
            Some(Root {
                alias: alias.clone(),
                labels: if label.is_empty() {
                    Vec::new()
                } else {
                    vec![label.clone()]
                },
                predicate: Some(equality),
                posting: true,
                rows,
            })
        }
        _ => None,
    }
}

/// Hop indexes from the hop binding the pinned node back to the root, or
/// `None` when the path leaves the tree or holds a hop that cannot be
/// inverted.
fn path_to_root(
    pinned: usize,
    ops: &[Op<'_>],
    producer: &BTreeMap<&String, usize>,
    root: &Root,
) -> Option<Vec<usize>> {
    let mut path = vec![pinned];
    let mut current = hop_at(ops, pinned);
    while *current.source != root.alias {
        let next = *producer.get(current.source)?;
        if path.contains(&next) {
            return None;
        }
        path.push(next);
        current = hop_at(ops, next);
    }
    for (position, &index) in path.iter().enumerate() {
        let hop = hop_at(ops, index);
        if hop.back_reference {
            return None;
        }
        // A starred hop binds its relationship list in pattern order, and a
        // chain of them is the executor's: only a lone, unnamed one inverts.
        if hop.length.is_some() && (path.len() > 1 || hop.rel_alias.is_some() || position > 0) {
            return None;
        }
    }
    Some(path)
}

/// The most selective pinned node of the tree, if starting there is worth
/// it.
fn choose_anchor(
    predicate: &Expression,
    ops: &[Op<'_>],
    producer: &BTreeMap<&String, usize>,
    root: &Root,
    catalog: &StatsCatalog,
) -> Option<Choice> {
    let mut best: Option<Choice> = None;
    for (&alias, &index) in producer {
        let hop = hop_at(ops, index);
        if hop.target_labels.len() > 1 {
            continue;
        }
        let Some(path) = path_to_root(index, ops, producer, root) else {
            continue;
        };
        let cost_hops: Vec<CostHop<'_>> = path
            .iter()
            .map(|&i| {
                let h = hop_at(ops, i);
                CostHop {
                    edge_type: h.edge_type.as_deref(),
                    direction_from_anchor: invert(h.direction),
                }
            })
            .collect();
        let candidate = if let Some(seek) = extract_node_id_conjunct(predicate, alias, None) {
            let short_enough = match (&seek.value.kind, root.rows) {
                (ExpressionKind::List(ids), Some(rows)) if seek.many => ids.len() as u64 <= rows,
                _ => true,
            };
            (short_enough
                && id_anchor_wins(
                    catalog,
                    id_rows(&seek.value, seek.many),
                    &cost_hops,
                    root.rows,
                ))
            .then_some(Choice {
                hop: index,
                rank: 0,
                kind: AnchorKind::Id(seek),
            })
        } else {
            let Some(label) = hop.target_labels.first() else {
                continue;
            };
            let Some(indexed) =
                extract_indexed_conjunct(predicate, alias, Some(label.as_str()), catalog, None)
            else {
                continue;
            };
            if indexed.label != *label {
                continue;
            }
            let rows = if indexed.multi {
                if root.posting {
                    continue;
                }
                let stats = catalog.label(label);
                let fits = matches!(
                    (stats.map(|s| s.node_count), root.rows),
                    (Some(target), Some(source)) if target <= source
                );
                if !fits {
                    continue;
                }
                stats
                    .and_then(|s| {
                        let ndv = s
                            .properties
                            .get(&indexed.property)?
                            .ndv
                            .filter(|n| *n > 0)?;
                        Some((s.node_count / ndv).max(1) as f64)
                    })
                    .unwrap_or(1.0)
            } else {
                1.0
            };
            id_anchor_wins(catalog, rows, &cost_hops, root.rows).then_some(Choice {
                hop: index,
                rank: if indexed.multi { 2 } else { 1 },
                kind: AnchorKind::Property(indexed),
            })
        };
        if let Some(candidate) = candidate {
            if best.as_ref().is_none_or(|b| candidate.rank < b.rank) {
                best = Some(candidate);
            }
        }
    }
    // A posting root is only replaced by a strictly better start.
    if root.posting {
        best = best.filter(|b| b.rank < 2);
    }
    best
}

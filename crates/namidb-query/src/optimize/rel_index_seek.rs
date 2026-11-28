//! Relationship-property index seek.
//!
//! `MATCH (a)-[r:T]->(b) WHERE r.p = $v` (or `-[r:T {p: $v}]->`, `r.p IN
//! $list`, `r.p > $lo AND r.p <= $hi`) lowers to
//! `Filter(r.p = $v, Expand(NodeScan(a), r:T, b))`, which scans every `a`.
//! When `(T, p)` has a relationship index, this pass anchors the scan on the
//! index instead:
//!
//! ```text
//! Filter(<whole predicate>,
//!   Expand(NodeById(a, id = __rixseek_a,
//!            CallProcedure(__namidb.rel_index_endpoints(T, p, dir, op, …)
//!                          YIELD node_id AS __rixseek_a)),
//!          r:T, b))
//! ```
//!
//! The procedure yields each distinct node at `a`'s end of a candidate
//! relationship; the Expand then binds the relationships and the other end,
//! and the untouched Filter re-checks the predicate (and anything pushed onto
//! the scan), so a stale or over-wide candidate never reaches a result.
//! `NAMIDB_REL_INDEX=0` disables the rewrite.

use super::expression_aliases;
use crate::cost::StatsCatalog;
use crate::parser::ast::{BinaryOp, Expression, ExpressionKind, Identifier, Literal};
use crate::parser::RelationshipDirection;
use crate::plan::{LogicalPlan, ShortestMode};

/// Procedure namespace / name the rewrite emits. Internal and undocumented;
/// calling it by hand is harmless (it only reads candidate node ids).
pub(crate) const PROC_NAMESPACE: &str = "__namidb";
pub(crate) const PROC_NAME: &str = "rel_index_endpoints";

fn enabled() -> bool {
    !std::env::var("NAMIDB_REL_INDEX").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

/// Run the rewrite over `plan`.
pub fn apply_rel_index_seek(plan: LogicalPlan, catalog: &StatsCatalog) -> LogicalPlan {
    if !enabled() {
        return plan;
    }
    rewrite(plan, catalog)
}

fn rewrite(mut plan: LogicalPlan, catalog: &StatsCatalog) -> LogicalPlan {
    for child in plan.children_mut() {
        let taken = std::mem::replace(child, LogicalPlan::Empty);
        *child = rewrite(taken, catalog);
    }
    let LogicalPlan::Filter { input, predicate } = plan else {
        return plan;
    };
    match try_seek(*input, &predicate, catalog) {
        Ok(input) | Err(input) => LogicalPlan::Filter {
            input: Box::new(input),
            predicate,
        },
    }
}

/// `Ok(rewritten Expand)` or `Err(the input unchanged)`.
#[allow(clippy::result_large_err)] // the Err hands the plan back by value
fn try_seek(
    input: LogicalPlan,
    predicate: &Expression,
    catalog: &StatsCatalog,
) -> Result<LogicalPlan, LogicalPlan> {
    let LogicalPlan::Expand {
        input: expand_input,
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
    } = input
    else {
        return Err(input);
    };
    let rebuild = |expand_input: Box<LogicalPlan>| LogicalPlan::Expand {
        input: expand_input,
        source: source.clone(),
        edge_type: edge_type.clone(),
        direction,
        rel_alias: rel_alias.clone(),
        target_alias: target_alias.clone(),
        target_labels: target_labels.clone(),
        length: length.clone(),
        optional,
        back_reference,
        shortest,
        path_binding: path_binding.clone(),
        unique_rels: unique_rels.clone(),
    };
    let eligible = length.is_none()
        && !optional
        && !back_reference
        && shortest == ShortestMode::None
        && path_binding.is_none()
        && unique_rels.is_empty();
    let (Some([edge_type_name]), Some(rel)) = (edge_type.as_deref(), rel_alias.as_deref()) else {
        return Err(rebuild(expand_input));
    };
    let LogicalPlan::NodeScan {
        label,
        alias,
        predicates,
        ..
    } = expand_input.as_ref()
    else {
        return Err(rebuild(expand_input));
    };
    if !eligible || *alias != source {
        return Err(rebuild(expand_input));
    }
    let Some(seek) = extract_seek(predicate, rel, edge_type_name, catalog) else {
        return Err(rebuild(expand_input));
    };
    let span = predicate.span;
    let slot = format!("__rixseek_{alias}");
    let text = |s: &str| Expression {
        kind: ExpressionKind::Literal(Literal::String(s.to_string())),
        span,
    };
    let dir = match direction {
        RelationshipDirection::Right => "out",
        RelationshipDirection::Left => "in",
        RelationshipDirection::Both => "both",
    };
    let mut args = vec![
        text(edge_type_name),
        text(&seek.property),
        text(dir),
        text(seek.op),
    ];
    args.extend(seek.values);
    let procedure = LogicalPlan::CallProcedure {
        namespace: Some(PROC_NAMESPACE.to_string()),
        name: PROC_NAME.to_string(),
        args,
        yield_items: vec![("node_id".to_string(), slot.clone())],
        limit_hint: None,
        node_projection: Default::default(),
    };
    let anchor = LogicalPlan::NodeById {
        input: Box::new(procedure),
        label: label.clone(),
        alias: alias.clone(),
        id: Expression {
            kind: ExpressionKind::Variable(Identifier::new(slot, span)),
            span,
        },
    };
    // Predicates already pushed onto the scan must survive the swap: they
    // become a filter on the anchor.
    let anchor = if predicates.is_empty() {
        anchor
    } else {
        let alias = alias.clone();
        let truth = Expression {
            kind: ExpressionKind::Literal(Literal::Boolean(true)),
            span,
        };
        LogicalPlan::Filter {
            input: Box::new(anchor),
            predicate: super::unique_lookup::with_scan_predicates(&truth, predicates, &alias),
        }
    };
    Ok(rebuild(Box::new(anchor)))
}

struct Seek {
    property: String,
    op: &'static str,
    values: Vec<Expression>,
}

/// `<rel>.<p>` with an index on `(edge_type, p)`.
fn indexed_property<'e>(
    expr: &'e Expression,
    rel: &str,
    edge_type: &str,
    catalog: &StatsCatalog,
) -> Option<&'e str> {
    let ExpressionKind::Property(access) = &expr.kind else {
        return None;
    };
    let ExpressionKind::Variable(var) = &access.target.kind else {
        return None;
    };
    (var.name == rel && catalog.has_relationship_index(edge_type, &access.key.name))
        .then_some(access.key.name.as_str())
}

/// A value the procedure can evaluate before any alias is bound.
fn constant(expr: &Expression) -> bool {
    expression_aliases(expr).is_empty()
}

fn null(span: crate::parser::SourceSpan) -> Expression {
    Expression {
        kind: ExpressionKind::Literal(Literal::Null),
        span,
    }
}

fn extract_seek(
    predicate: &Expression,
    rel: &str,
    edge_type: &str,
    catalog: &StatsCatalog,
) -> Option<Seek> {
    let terms = super::split_and_terms(predicate);
    // Equality first, then IN, then a range: the narrowest probe wins.
    for term in &terms {
        if let ExpressionKind::Binary {
            op: BinaryOp::Eq,
            left,
            right,
        } = &term.kind
        {
            for (prop, value) in [(left, right), (right, left)] {
                if let Some(p) = indexed_property(prop, rel, edge_type, catalog) {
                    if constant(value) {
                        return Some(Seek {
                            property: p.to_string(),
                            op: "eq",
                            values: vec![(**value).clone()],
                        });
                    }
                }
            }
        }
    }
    for term in &terms {
        if let ExpressionKind::In { item, list } = &term.kind {
            if let Some(p) = indexed_property(item, rel, edge_type, catalog) {
                if constant(list) {
                    return Some(Seek {
                        property: p.to_string(),
                        op: "in",
                        values: vec![(**list).clone()],
                    });
                }
            }
        }
    }
    // Range: the first lower and first upper bound on one property.
    let mut property: Option<String> = None;
    let mut lower: Option<Expression> = None;
    let mut upper: Option<Expression> = None;
    for term in &terms {
        let ExpressionKind::Binary { op, left, right } = &term.kind else {
            continue;
        };
        let (prop, value, is_lower) = match op {
            BinaryOp::Gt | BinaryOp::Ge => {
                if indexed_property(left, rel, edge_type, catalog).is_some() {
                    (left, right, true)
                } else {
                    (right, left, false)
                }
            }
            BinaryOp::Lt | BinaryOp::Le => {
                if indexed_property(left, rel, edge_type, catalog).is_some() {
                    (left, right, false)
                } else {
                    (right, left, true)
                }
            }
            _ => continue,
        };
        let Some(p) = indexed_property(prop, rel, edge_type, catalog) else {
            continue;
        };
        if !constant(value) || property.as_deref().is_some_and(|q| q != p) {
            continue;
        }
        property = Some(p.to_string());
        let slot = if is_lower { &mut lower } else { &mut upper };
        if slot.is_none() {
            *slot = Some((**value).clone());
        }
    }
    let property = property?;
    let span = predicate.span;
    Some(Seek {
        property,
        op: "range",
        values: vec![
            lower.unwrap_or_else(|| null(span)),
            upper.unwrap_or_else(|| null(span)),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;
    use crate::plan::lower;

    fn plan_for(q: &str, catalog: &StatsCatalog) -> String {
        let plan = crate::optimize::optimize(lower(&parse(q).unwrap()).unwrap(), catalog);
        format!("{plan:?}")
    }

    #[test]
    fn indexed_relationship_predicates_anchor_on_the_index() {
        let catalog = StatsCatalog::empty().with_relationship_indexes(&[("R", "w")]);
        for q in [
            "MATCH (a)-[r:R]->(b) WHERE r.w = $v RETURN a, b",
            "MATCH (a)-[r:R {w: 3}]->(b) RETURN a, b",
            "MATCH (a)-[:R {w: 3}]->(b) RETURN a, b",
            "MATCH (a:A)<-[r:R]-(b) WHERE r.w IN [1, 2] RETURN a",
            "MATCH (a)-[r:R]-(b) WHERE r.w > 1 AND r.w <= 9 RETURN a",
        ] {
            let p = plan_for(q, &catalog);
            assert!(p.contains(PROC_NAME), "{q}: {p}");
        }
    }

    #[test]
    fn unindexed_or_correlated_predicates_keep_the_scan() {
        let catalog = StatsCatalog::empty().with_relationship_indexes(&[("R", "w")]);
        for q in [
            "MATCH (a)-[r:R]->(b) WHERE r.x = 1 RETURN a",
            "MATCH (a)-[r:S]->(b) WHERE r.w = 1 RETURN a",
            "MATCH (a)-[r:R]->(b) WHERE r.w = a.k RETURN a",
            "MATCH (a)-[r:R*1..2]->(b) RETURN a",
        ] {
            let p = plan_for(q, &catalog);
            assert!(!p.contains(PROC_NAME), "{q}: {p}");
        }
        let p = plan_for(
            "MATCH (a)-[r:R]->(b) WHERE r.w = 1 RETURN a",
            &StatsCatalog::empty(),
        );
        assert!(!p.contains(PROC_NAME), "{p}");
    }
}

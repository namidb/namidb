//! Push a statement's `LIMIT` into an unbounded ranking procedure.
//!
//! `CALL search.bm25({...})` without `k` returns every match, best first
//! (score descending, `NodeId` ascending on ties), and the exact top `n` of
//! that ranking is its first `n` rows. So when the only things between the
//! procedure and a `LIMIT` are row-preserving projections, and the limit's
//! order is either none or the procedure's own `score DESC`, ranking the
//! first `skip + limit` documents gives the same rows as ranking all of them
//! and truncating afterwards. The pass records `skip + limit` as the
//! procedure's `limit_hint`; the `TopN` stays in place and still applies the
//! skip, the limit and the sort, so the hint changes cost, never rows.
//!
//! Deliberately narrow:
//!
//! * only `search.bm25`: an ANN result is not prefix-stable across `k`
//!   (`search.vector`, `db.index.vector.queryNodes`), and a hybrid fusion's
//!   depth depends on `k` (`search.hybrid`);
//! * only non-distinct `Project`s in between: a `Filter`, `Unwind`,
//!   `Aggregate`, `Distinct`, join or subquery changes which rows reach the
//!   limit;
//! * one sort key at most, and it must be the yielded `score`, descending.
//!
//! `NAMIDB_SEARCH_LIMIT_PUSHDOWN=0` disables the pass (the 3.5.4 plans).

use crate::parser::ast::{Expression, ExpressionKind};
use crate::parser::OrderDirection;
use crate::plan::logical::{LogicalPlan, OrderKey, ProcedureLimitHint, ProjectionItem, RowCount};

/// Environment switch of this pass (default on).
pub const LIMIT_PUSHDOWN_ENV: &str = "NAMIDB_SEARCH_LIMIT_PUSHDOWN";

/// Whether the pass runs (default on).
pub fn limit_pushdown_enabled() -> bool {
    namidb_storage::search_query_telemetry::env_flag(LIMIT_PUSHDOWN_ENV, true)
}

/// Annotate every eligible ranking procedure under a `TopN` with its limit
/// hint, and clear every other hint. The result depends only on the plan's
/// shape, so the pass is idempotent and re-running it after a rewrite of a
/// `TopN` (pagination replaces its skip and limit) keeps the hints exact.
pub fn apply_procedure_limit(mut plan: LogicalPlan) -> LogicalPlan {
    clear(&mut plan);
    if limit_pushdown_enabled() {
        annotate(&mut plan);
    }
    plan
}

fn clear(plan: &mut LogicalPlan) {
    if let LogicalPlan::CallProcedure { limit_hint, .. } = plan {
        *limit_hint = None;
    }
    for child in plan.children_mut() {
        clear(child);
    }
}

fn annotate(plan: &mut LogicalPlan) {
    if let LogicalPlan::TopN {
        input,
        keys,
        skip,
        limit,
    } = plan
    {
        // An ORDER BY without LIMIT is a TopN with an unbounded limit: it
        // bounds nothing.
        let unbounded = *limit == RowCount::Const(u64::MAX);
        if let Some(slot) = eligible_procedure(input, keys).filter(|_| !unbounded) {
            *slot = Some(ProcedureLimitHint {
                skip: skip.clone(),
                limit: limit.clone(),
            });
        }
    }
    for child in plan.children_mut() {
        annotate(child);
    }
}

/// The `limit_hint` slot of the `search.bm25` call reachable from a `TopN`
/// input through row-preserving projections only, when the `TopN`'s keys
/// keep the procedure's order.
fn eligible_procedure<'a>(
    mut plan: &'a mut LogicalPlan,
    keys: &[OrderKey],
) -> Option<&'a mut Option<ProcedureLimitHint>> {
    // The binding the single sort key reads, renamed back through each
    // projection on the way down; `None` for a pure LIMIT.
    let mut key_binding: Option<String> = match keys {
        [] => None,
        [key] if key.direction == OrderDirection::Desc => Some(variable(&key.expression)?),
        _ => return None,
    };
    loop {
        match plan {
            LogicalPlan::Project {
                input,
                items,
                distinct: false,
                ..
            } => {
                if let Some(binding) = key_binding.as_mut() {
                    *binding = renamed_through(items, binding)?;
                }
                plan = input;
            }
            LogicalPlan::CallProcedure {
                namespace,
                name,
                yield_items,
                limit_hint,
                ..
            } if namespace.as_deref() == Some("search") && name == "bm25" => {
                if let Some(binding) = key_binding {
                    let score = yield_items
                        .iter()
                        .find(|(source, _)| source == "score")
                        .map(|(_, bind)| bind.as_str())
                        .or(yield_items.is_empty().then_some("score"))?;
                    if binding != score {
                        return None;
                    }
                }
                return Some(limit_hint);
            }
            _ => return None,
        }
    }
}

/// What `binding` was called below a projection: the variable an item
/// aliased to it projects, or the binding itself when no item defines it
/// (it passes through). `None` when an item computes it.
fn renamed_through(items: &[ProjectionItem], binding: &str) -> Option<String> {
    match items.iter().find(|item| item.alias == binding) {
        Some(item) => variable(&item.expression),
        None => Some(binding.to_string()),
    }
}

fn variable(expression: &Expression) -> Option<String> {
    match &expression.kind {
        ExpressionKind::Variable(identifier) => Some(identifier.name.clone()),
        _ => None,
    }
}

impl ProcedureLimitHint {
    /// `skip + limit` when both are plan-time constants.
    pub fn bound(&self) -> Option<u64> {
        Some(self.skip.as_const()?.saturating_add(self.limit.as_const()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cost::StatsCatalog;

    static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const BM25: &str = "CALL search.bm25({label: 'Doc', text_property: 'body', query: 'x'})";

    fn plan_of(cypher: &str) -> LogicalPlan {
        let query = crate::parse(cypher).unwrap_or_else(|e| panic!("{cypher}: {e:?}"));
        crate::optimize::optimize(crate::lower(&query).unwrap(), &StatsCatalog::empty())
    }

    fn hints(plan: &LogicalPlan, out: &mut Vec<Option<ProcedureLimitHint>>) {
        if let LogicalPlan::CallProcedure { limit_hint, .. } = plan {
            out.push(limit_hint.clone());
        }
        for child in plan.children() {
            hints(child, out);
        }
    }

    fn hint(cypher: &str) -> Option<ProcedureLimitHint> {
        let _guard = ENV.lock().unwrap_or_else(|p| p.into_inner());
        let mut out = Vec::new();
        hints(&plan_of(cypher), &mut out);
        assert_eq!(out.len(), 1, "{cypher}");
        out.pop().unwrap()
    }

    fn bound(cypher: &str) -> Option<u64> {
        hint(cypher).map(|hint| hint.bound().expect("constant hint"))
    }

    #[test]
    fn a_plain_limit_bounds_the_ranking() {
        assert_eq!(
            bound(&format!("{BM25} YIELD node RETURN node.id LIMIT 10")),
            Some(10)
        );
        assert_eq!(
            bound(&format!("{BM25} YIELD node, score RETURN node LIMIT 3")),
            Some(3)
        );
        assert_eq!(
            bound(&format!(
                "{BM25} YIELD node, score RETURN node.id SKIP 5 LIMIT 10"
            )),
            Some(15)
        );
        // A renamed node column.
        assert_eq!(
            bound(&format!("{BM25} YIELD node AS d RETURN d.id LIMIT 4")),
            Some(4)
        );
        // Through a WITH.
        assert_eq!(
            bound(&format!(
                "{BM25} YIELD node, score WITH node, score LIMIT 7 RETURN node.id, score"
            )),
            Some(7)
        );
    }

    #[test]
    fn score_descending_keeps_the_procedure_order() {
        assert_eq!(
            bound(&format!(
                "{BM25} YIELD node, score RETURN node.id, score ORDER BY score DESC LIMIT 10"
            )),
            Some(10)
        );
        assert_eq!(
            bound(&format!(
                "{BM25} YIELD node, score RETURN node.id AS id, score AS s ORDER BY s DESC LIMIT 6"
            )),
            Some(6)
        );
        assert_eq!(
            bound(&format!(
                "{BM25} YIELD node AS d, score AS relevance RETURN d.id ORDER BY relevance DESC LIMIT 2"
            )),
            Some(2)
        );
        assert_eq!(
            bound(&format!(
                "{BM25} YIELD node, score WITH node, score AS s RETURN node.id ORDER BY s DESC LIMIT 5"
            )),
            Some(5)
        );
    }

    #[test]
    fn a_param_limit_is_resolved_at_execution() {
        let hint = hint(&format!(
            "{BM25} YIELD node RETURN node.id SKIP $s LIMIT $n"
        ))
        .unwrap();
        assert_eq!(hint.skip, RowCount::Param("s".into()));
        assert_eq!(hint.limit, RowCount::Param("n".into()));
        assert_eq!(hint.bound(), None);
    }

    #[test]
    fn shapes_that_change_the_rows_before_the_limit_get_no_hint() {
        for cypher in [
            format!("{BM25} YIELD node, score RETURN node.id ORDER BY score ASC LIMIT 10"),
            format!("{BM25} YIELD node, score RETURN node.id ORDER BY score LIMIT 10"),
            format!("{BM25} YIELD node, score RETURN node.id ORDER BY node.id DESC LIMIT 10"),
            format!(
                "{BM25} YIELD node, score RETURN node.id ORDER BY score DESC, node.id LIMIT 10"
            ),
            format!(
                "{BM25} YIELD node, score RETURN node.id AS score ORDER BY score DESC LIMIT 10"
            ),
            format!("{BM25} YIELD node, score WITH node, score WHERE score > 1.0 RETURN node.id LIMIT 10"),
            format!("{BM25} YIELD node RETURN DISTINCT node.id LIMIT 10"),
            format!("{BM25} YIELD node WITH DISTINCT node.id AS id RETURN id LIMIT 10"),
            format!("{BM25} YIELD node RETURN count(*) AS n LIMIT 10"),
            format!("{BM25} YIELD node UNWIND [1, 2] AS x RETURN node.id, x LIMIT 10"),
            format!("{BM25} YIELD node RETURN node.id"),
            format!("{BM25} YIELD node, score RETURN node.id ORDER BY score DESC"),
            "CALL search.vector({label: 'Doc', property: 'emb', query: [1.0, 0.0], k: 50}) \
             YIELD node RETURN node.id LIMIT 10"
                .to_string(),
            "CALL search.hybrid({label: 'Doc', query_text: 'x', text_property: 'body', k: 50}) \
             YIELD node RETURN node.id LIMIT 10"
                .to_string(),
        ] {
            assert_eq!(hint(&cypher), None, "{cypher}");
        }
    }

    #[test]
    fn explain_names_the_hint() {
        let _guard = ENV.lock().unwrap_or_else(|p| p.into_inner());
        let text = crate::plan::explain::explain(&plan_of(&format!(
            "{BM25} YIELD node, score RETURN node.id ORDER BY score DESC SKIP 2 LIMIT 10"
        )));
        assert!(text.contains("limit_hint=12"), "{text}");
        let text = crate::plan::explain::explain(&plan_of(&format!(
            "{BM25} YIELD node RETURN node.id LIMIT $n"
        )));
        assert!(text.contains("limit_hint=0+$n"), "{text}");
    }

    #[test]
    fn the_switch_turns_the_pass_off_and_the_pass_is_idempotent() {
        let _guard = ENV.lock().unwrap_or_else(|p| p.into_inner());
        let cypher = format!("{BM25} YIELD node RETURN node.id LIMIT 10");
        let plan = plan_of(&cypher);
        assert_eq!(apply_procedure_limit(plan.clone()), plan);
        std::env::set_var(LIMIT_PUSHDOWN_ENV, "0");
        let off = plan_of(&cypher);
        std::env::remove_var(LIMIT_PUSHDOWN_ENV);
        let mut out = Vec::new();
        hints(&off, &mut out);
        assert_eq!(out, vec![None]);
    }

    #[test]
    fn pagination_moves_the_hint_with_the_window() {
        let _guard = ENV.lock().unwrap_or_else(|p| p.into_inner());
        let call = LogicalPlan::CallProcedure {
            namespace: Some("search".into()),
            name: "bm25".into(),
            args: Vec::new(),
            yield_items: Vec::new(),
            // Stale: computed for a 10-row window.
            limit_hint: Some(ProcedureLimitHint {
                skip: RowCount::Const(0),
                limit: RowCount::Const(10),
            }),
            node_projection: Default::default(),
        };
        let plan = LogicalPlan::TopN {
            input: Box::new(call),
            keys: Vec::new(),
            skip: RowCount::Const(0),
            limit: RowCount::Const(10),
        };
        let paged = crate::pagination::paginate_plan(
            plan,
            Some(&crate::pagination::Cursor::from_skip(20)),
            5,
        );
        let mut out = Vec::new();
        hints(&paged, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].as_ref().and_then(ProcedureLimitHint::bound),
            Some(25)
        );
    }
}

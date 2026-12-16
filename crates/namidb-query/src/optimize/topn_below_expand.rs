//! 3.7: a top-k whose keys are bound before a trailing Expand ranks the
//! Expand's input first.
//!
//! ```text
//! TopN keys=[k..] skip=s limit=l
//!   Expand source=a ... target=b          (single hop)
//!     input                               (binds every variable k.. reads)
//! ```
//!
//! Every row the Expand produces carries the keys of the input row it came
//! from, and the Expand emits the rows of each input row together, in input
//! order. So the plain order of its output, (keys, position), is the order
//! of (the input row's keys and position, then the hop's own order), and
//! the first `s + l` rows of it come from the best-ranked input rows. The
//! executor (`exec::late_expand::try_topn_below_expand`) ranks the input,
//! expands it in that order and stops once `s + l` rows are produced, so a
//! hop from thousands of rows to their creators (say) runs for the few
//! dozen that are returned. The rule is recognised on the settled plan and
//! leaves the plan tree as it is; `EXPLAIN` names it in a `# route:` line.
//!
//! It applies only when the answer cannot change:
//!
//! * the hop is a single, non-shortest hop without a path binding that does
//!   not re-bind a variable (no back-reference), so its rows are the input
//!   row plus the edge and endpoint;
//! * no key reads the hop's endpoint or relationship, so a key has the same
//!   value on the input row and on every row expanded from it;
//! * no key can raise an error ([`key_cannot_fail`]): the keys are now
//!   evaluated on input rows that expand into nothing, which the plain path
//!   never evaluated;
//! * nothing sits between the TopN and the Expand.
//!
//! `NAMIDB_TOPN_BELOW_EXPAND=0` turns it off.

use std::collections::BTreeSet;

use crate::parser::{Expression, ExpressionKind, RelationshipDirection};
use crate::plan::logical::{LogicalPlan, OrderKey};
use crate::plan::ShortestMode;

/// The environment switch (on by default).
pub const TOPN_BELOW_EXPAND_ENV: &str = "NAMIDB_TOPN_BELOW_EXPAND";

thread_local! {
    static TEST_SWITCH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Override `NAMIDB_TOPN_BELOW_EXPAND` on the CURRENT thread (`None`
/// restores the process setting). For tests.
pub fn set_enabled_for_tests(on: Option<bool>) {
    TEST_SWITCH.with(|cell| cell.set(on));
}

/// Whether the rule is on for this thread.
pub fn enabled() -> bool {
    static PROCESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    TEST_SWITCH.with(std::cell::Cell::get).unwrap_or_else(|| {
        *PROCESS.get_or_init(|| {
            !matches!(
                std::env::var(TOPN_BELOW_EXPAND_ENV)
                    .ok()
                    .map(|raw| raw.trim().to_ascii_lowercase())
                    .as_deref(),
                Some("0" | "false" | "off" | "no")
            )
        })
    })
}

/// The trailing single hop of a qualifying TopN.
pub(crate) struct TrailingExpand<'p> {
    /// The Expand node itself.
    pub(crate) plan: &'p LogicalPlan,
    pub(crate) input: &'p LogicalPlan,
    pub(crate) source: &'p str,
    pub(crate) edge_type: Option<&'p [String]>,
    pub(crate) direction: RelationshipDirection,
    pub(crate) rel_alias: Option<&'p str>,
    pub(crate) target_alias: &'p str,
    pub(crate) target_labels: &'p [String],
    pub(crate) optional: bool,
    pub(crate) unique_rels: &'p crate::plan::UniqueRels,
}

/// The trailing hop of `TopN { input, keys }` when the rule applies (see
/// the module documentation), whether or not the switch is on.
pub(crate) fn trailing_expand<'p>(
    input: &'p LogicalPlan,
    keys: &[OrderKey],
) -> Option<TrailingExpand<'p>> {
    let LogicalPlan::Expand {
        input: below,
        source,
        edge_type,
        direction,
        rel_alias,
        target_alias,
        target_labels,
        length: None,
        optional,
        back_reference: false,
        shortest: ShortestMode::None,
        path_binding: None,
        unique_rels,
    } = input
    else {
        return None;
    };
    if keys.is_empty() {
        return None;
    }
    let mut read = BTreeSet::new();
    for key in keys {
        if !key_cannot_fail(&key.expression) {
            return None;
        }
        read.extend(super::expression_aliases(&key.expression));
    }
    if read.contains(target_alias.as_str())
        || rel_alias.as_deref().is_some_and(|rel| read.contains(rel))
    {
        return None;
    }
    // Every key must read something bound below the hop: a key of literals
    // and parameters alone ranks nothing, and the plain path serves it.
    if read.is_empty() {
        return None;
    }
    Some(TrailingExpand {
        plan: input,
        input: below,
        source,
        edge_type: edge_type.as_deref(),
        direction: *direction,
        rel_alias: rel_alias.as_deref(),
        target_alias,
        target_labels,
        optional: *optional,
        unique_rels,
    })
}

/// Whether evaluating `expr` can never raise an error: literals,
/// parameters, variables, and property reads of those (a property of a
/// value that is not a node, relationship or map is null, never an error).
fn key_cannot_fail(expr: &Expression) -> bool {
    match &expr.kind {
        ExpressionKind::Literal(_) | ExpressionKind::Parameter(_) | ExpressionKind::Variable(_) => {
            true
        }
        ExpressionKind::Property(access) => key_cannot_fail(&access.target),
        _ => false,
    }
}

/// The `EXPLAIN` footer line of a TopN the rule applies to.
pub(crate) fn route_note(input: &LogicalPlan, keys: &[OrderKey]) -> Option<String> {
    if !enabled() {
        return None;
    }
    let hop = trailing_expand(input, keys)?;
    Some(format!(
        "# route: TopN below Expand → ranks the rows before the hop to {} first",
        hop.target_alias
    ))
}

//! Logical plan IR + lowering from the parsed AST.
//!
//! The pipeline is:
//!
//! ```text
//! ast::Query ──lower──▶ LogicalPlan ──explain/execute──▶ string / rows
//! ```
//!
//! See [`docs/rfc/008-logical-plan-ir.md`](../../../../docs/rfc/008-logical-plan-ir.md).

pub mod explain;
pub mod logical;
pub mod lower;
pub mod unique_rels;

pub use explain::{
    collect_route_notes, explain, explain_plan_lines, explain_query, explain_query_raw,
    explain_query_raw_tree, explain_query_raw_tree_verbose, explain_query_raw_verbose,
    explain_query_tree, explain_query_tree_verbose, explain_query_verbose, explain_tree,
    explain_tree_verbose, explain_verbose, ExplainNode, RuntimeStats,
};
pub use logical::{
    output_columns, AggregateExpr, LogicalPlan, OrderKey, ProcNodeProjection, ProcedureLimitHint,
    ProjectionItem, RowCount, ShortestMode,
};
pub use lower::{
    lower, set_endpoint_value_hoist_for_tests, set_plan_memory_limit, LowerError, LowerErrorKind,
    PLAN_BYTES_PER_STEP, PLAN_MEMORY_FLOOR_BYTES,
};
pub use unique_rels::{set_pairwise_unique_rels_for_tests, UniqueRels};

//! # namidb-query
//!
//! Cypher / GQL parser, cost-based optimizer and vectorized morsel-driven
//! executor.
//!
//! The crate is organised as a pipeline:
//!
//! 1. [`parser`] — Cypher source text → AST
//! 2. [`plan`] — logical plan IR + lowering (AST → `LogicalPlan`)
//! 3. [`optimize`] — cost-based optimizer (`LogicalPlan` → optimised `LogicalPlan`)
//! 4. [`exec`] — morsel-driven vectorized executor (`LogicalPlan` → result stream)
//!
//! See [`docs/rfc/004-cypher-subset.md`](../../../docs/rfc/004-cypher-subset.md)
//! for the v0 Cypher subset.

#![warn(rust_2018_idioms)]

pub mod cost;
pub mod exec;
pub mod optimize;
pub mod pagination;
pub mod parser;
pub mod plan;
pub mod plan_cache;
pub mod profile;

pub use pagination::{
    next_cursor, next_cursor_keyset, paginate_plan, paginate_plan_keyset, Cursor, CursorError,
    CursorKeyset,
};
pub use plan_cache::{parse_lower_optimize, query_text_hash, PlanError};
pub use profile::{profile_query_tree, ProfileError};

pub use cost::{
    estimate, BindingMeta, Cardinality, EdgeTypeStats, LabelStats, PropStats, StatsCatalog,
};
// 3.6 fddl
pub use exec::{
    cancel_filter_membership_carries, current_query_memory, eligibility_cache_hits,
    enforce_node_unique_constraints, evaluate, execute, execute_factor_path, execute_flat_path,
    execute_with_limits, execute_write, execute_write_checked_with_deadline, execute_write_staged,
    execute_write_staged_with_deadline, execute_write_with_deadline, factorize_enabled,
    filter_membership_carries, filter_membership_carry_pending, filter_membership_ids_for_tests,
    filter_membership_paths, filter_membership_seek_budget, filter_membership_seek_budget_declines,
    filter_membership_seek_cache_hits, filter_membership_seek_ids_for_tests,
    filter_membership_seek_speculation, filter_membership_seeks, filter_membership_sst_key_reads,
    process_resident_bytes, resident_memory_probe, set_filter_membership_carry_for_tests,
    set_filter_membership_seek_cap_for_tests, set_filter_membership_seek_enabled,
    set_filter_membership_seek_population_divisor, set_vector_member_scan_enabled,
    show_constraints_rows, show_indexes_columns, show_indexes_rows, show_indexes_rows_with,
    show_schema_columns, system_memory_bytes, text_analyzer_state, vector_member_scans,
    with_auto_index_hints, with_query_memory, AutoIndexHints, EvalError, ExecError,
    FilterMembershipCarries, MemoryProbe, Params, QueryMemoryBudget, QueryMemoryExceeded,
    QueryMemoryPool, QueryMemoryScope, Row, RuntimeValue, WriteOutcome,
};
pub use exec::{merge_lookup_stats, MergeLookupStats};
// 3.8 (S8): background filter-set builds and the open-time partitions.
pub use exec::{
    filter_membership_builds, filter_membership_builds_pending, filter_partition_warm,
    set_filter_membership_builds_for_tests, set_filter_membership_queue_for_tests,
    warm_filter_partitions, FilterMembershipBuilds, FilterPartitionWarm, WarmFilterSets,
};
// 3.6 l
pub use exec::{
    filter_membership_seek_multi_value_lookups, filter_membership_speculation_skips,
    filter_membership_speculative_dropped_seconds,
    set_filter_membership_seek_multi_value_for_tests, set_filter_membership_speculation_for_tests,
    FilterMembershipSpeculation, FilterMembershipSpeculationSkips,
};
// 3.6 fw2: progress-reporting write entry points.
pub use exec::{execute_write_checked_reporting, execute_write_staged_reporting, WriteProgress};
pub use optimize::{convert_cross_to_hash, normalize_filters, optimize, predicate_pushdown};
pub use parser::{parse, ParseError, ParseResult, Query, MAX_PATTERN_STEPS, MAX_STATEMENT_DEPTH};

/// Stack size of the threads statements run on in the server (its runtime
/// threads and the hybrid second-leg thread) and in the Python client.
///
/// Parsing, lowering, the optimiser passes, `EXPLAIN`, execution and
/// dropping a plan recurse once per level of the plan, and a statement may
/// build up to [`MAX_STATEMENT_DEPTH`] levels. 16 MiB held about 1,250
/// `WITH … WHERE` levels in a release build, under the limit; 64 MiB holds
/// every measured statement shape at the limit with room to spare (an
/// overflow aborts the whole process). Only the pages a statement touches
/// are ever resident.
pub const STATEMENT_THREAD_STACK_BYTES: usize = 64 * 1024 * 1024;
pub use plan::{
    collect_route_notes, explain, explain_plan_lines, explain_query, explain_query_raw,
    explain_query_raw_tree, explain_query_raw_tree_verbose, explain_query_raw_verbose,
    explain_query_tree, explain_query_tree_verbose, explain_query_verbose, explain_tree,
    explain_tree_verbose, explain_verbose, lower, output_columns, AggregateExpr, ExplainNode,
    LogicalPlan, LowerError, LowerErrorKind, RuntimeStats,
};
pub use plan::{set_plan_memory_limit, PLAN_BYTES_PER_UNIQUE_PAIR, PLAN_MEMORY_FLOOR_BYTES};

/// The result column list for a finished statement, in `RETURN` order.
///
/// Rows are `BTreeMap`s, so the column list read off a row is sorted by name:
/// `RETURN 3 AS c, 1 AS a, 2 AS b` reported `[a, b, c]`. Only the plan
/// remembers the clause order, so it is the authority — but only ever to
/// REORDER. If the plan's names are not exactly the row's names, the plan is
/// not describing these rows and the row keys stay authoritative.
///
/// With no rows the plan is the only description of the result shape, and
/// reporting that shape beats reporting an empty column list.
pub fn result_columns(plan: &LogicalPlan, rows: &[Row]) -> Vec<String> {
    let from_rows = || -> Vec<String> {
        rows.first()
            .map(|row| row.bindings.keys().map(|name| name.to_string()).collect())
            .unwrap_or_default()
    };
    let Some(ordered) = output_columns(plan) else {
        return from_rows();
    };
    // A duplicate alias (`RETURN n AS x, n AS x`) makes the plan list a
    // multiset while a row is a set, so no comparison against the row can be
    // trusted: with `ordered = [x, x]` and bindings `{x, y}` a length-plus-
    // containment test passes while silently dropping `y`. Hand those back to
    // the row keys, which are at least self-consistent.
    let distinct: std::collections::BTreeSet<&String> = ordered.iter().collect();
    if distinct.len() != ordered.len() {
        return from_rows();
    }
    match rows.first() {
        None => ordered,
        Some(first) => {
            let describes_rows = distinct.len() == first.bindings.len()
                && ordered.iter().all(|name| first.bindings.contains_key(name));
            if describes_rows {
                ordered
            } else {
                from_rows()
            }
        }
    }
}

/// Lower + optimize. The convenience entry point that the executor and
/// CLI use by default. Tests that need the raw lowering should call
/// [`lower`] directly. RFC-011 §1.
pub fn plan(query: &Query, catalog: &StatsCatalog) -> Result<LogicalPlan, LowerError> {
    Ok(optimize(lower(query)?, catalog))
}

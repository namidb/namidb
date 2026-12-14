//! Naïve tree-walking executor for the milestone.
//!
//! Consumes a [`LogicalPlan`] and a [`Snapshot`], producing all matching
//! rows eagerly. Streaming and morsel-driven execution arrive.
//!
//! See [`docs/rfc/008-logical-plan-ir.md`](../../../../docs/rfc/008-logical-plan-ir.md)
//! §"API del executor".

pub mod apply_join; // 3.7
pub mod auto_index;
pub mod batched_list; // 3.8
                      // 3.7: columnar expand-to-aggregate.
pub mod col_agg;
// 3.6 fmw: concurrent write statements.
pub mod concurrent;
pub mod delete_batch;
pub(crate) mod edge_row_batch; // 3.6 c-edges
pub mod endpoint_prefilter; // 3.7
pub mod expr;
pub mod factor;
pub mod fast_keys; // 3.8
pub mod fusion;
pub mod graph_routes;
pub mod id_chain; // 3.7
pub(crate) mod id_hash; // 3.7
pub mod id_lists; // 3.8
pub mod id_pipe; // 3.7
pub mod late_bind; // 3.8
pub mod late_expand; // 3.7
pub mod late_topn;
pub mod leapfrog;
pub mod limits;
pub mod math_fns;
pub mod memory;
pub mod node_props; // 3.7
pub mod path_count;
pub mod path_length; // 3.7
pub mod pipeline;
pub mod stream_pipe;
// 3.6 c-plan
pub(crate) mod early_refusal;
pub(crate) mod expand_scan;
pub mod in_sets;
pub mod plan_limits;
// 3.6 c-v2
pub mod parallel_legs;
// 3.6 fpl
pub(crate) mod correlated_probe;
pub mod plan_routes;
pub(crate) mod procedure_apply;
pub mod subquery_memo; // 3.7
                       // 3.6 c-call: procedures inside write statements.
pub mod procedure_writes;
pub mod rel_index;
pub(crate) mod rel_page;
pub mod rel_prefilter; // 3.8
pub mod routing_cache; // 3.7
pub mod row;
pub mod show;
pub mod spatial;
pub mod temporal;
pub mod text_scoring;
pub mod traversal_shapes; // 3.8
pub mod traversal_work;
pub mod value;
pub(crate) mod value_type; // 3.7
pub mod vector_routes;
pub mod walker;
pub mod write_key_batch; // 3.6 gate r3 (FIELD2-2, F5)
pub(crate) mod write_preseed;
pub mod writer;

pub use auto_index::{with_auto_index_hints, AutoIndexHints};
pub use delete_batch::{delete_batch_stats, DeleteBatchStats};
pub use expr::{evaluate, EvalError, Params};
pub use factor::{
    factorize_enabled, FactorArena, FactorIdx, FactorNode, FactorRowSet, Slot, FACTOR_ROOT,
};
pub use leapfrog::{LeapfrogIntersect, MergeSortedUnion, OrdIterator, SortedSliceIter};
pub use memory::{
    current_query_memory, parse_unreclaimable_resident, process_resident_bytes,
    resident_memory_probe, system_memory_bytes, with_query_memory, write_lookup_meter_stops,
    MemoryProbe, QueryMemoryBudget, QueryMemoryExceeded, QueryMemoryPool, QueryMemoryScope,
};
pub use row::Row;
pub use show::{
    show_constraints_rows, show_indexes_columns, show_indexes_rows, show_indexes_rows_with,
    show_schema_columns, text_analyzer_state,
};
pub use spatial::CypherPoint;
pub use temporal::CypherDuration;
pub use value::{NodeValue, RelValue, RuntimeValue};
pub use walker::{
    cancel_filter_membership_carries, eligibility_cache_hits, execute, execute_factor_path,
    execute_flat_path, execute_with_limits, filter_membership_carries,
    filter_membership_carry_pending, filter_membership_ids_for_tests, filter_membership_paths,
    filter_membership_seek_budget, filter_membership_seek_budget_declines,
    filter_membership_seek_cache_hits, filter_membership_seek_ids_for_tests,
    filter_membership_seek_speculation, filter_membership_seeks, filter_membership_sst_key_reads,
    set_filter_membership_carry_for_tests, set_filter_membership_seek_cap_for_tests,
    set_filter_membership_seek_enabled, set_filter_membership_seek_population_divisor,
    set_vector_member_scan_enabled, vector_member_scans, ExecError, FilterMembershipCarries,
};
// 3.8 (S8): background filter-set builds and the open-time partitions.
pub use walker::{
    filter_membership_builds, filter_membership_builds_pending, filter_partition_warm,
    set_filter_membership_builds_for_tests, set_filter_membership_queue_for_tests,
    warm_filter_partitions, FilterMembershipBuilds, FilterPartitionWarm, WarmFilterSets,
};
// 3.6 l
pub use walker::{
    filter_membership_seek_multi_value_lookups, filter_membership_speculation_skips,
    filter_membership_speculative_dropped_seconds,
    set_filter_membership_seek_multi_value_for_tests, set_filter_membership_speculation_for_tests,
    FilterMembershipSpeculation, FilterMembershipSpeculationSkips,
};
// 3.6 fddl
pub use writer::{
    enforce_node_unique_constraints, execute_write, execute_write_checked_with_deadline,
    execute_write_staged, execute_write_staged_with_deadline, execute_write_with_deadline,
    WriteOutcome,
};
pub use writer::{merge_lookup_stats, MergeLookupStats};
// 3.6 fw2: progress-reporting write entry points.
pub use writer::{execute_write_checked_reporting, execute_write_staged_reporting, WriteProgress};
// 3.6 fmw
pub use writer::execute_write_checked_prepared;

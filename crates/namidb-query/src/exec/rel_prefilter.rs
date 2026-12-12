//! Relationship predicates and values on the adjacency read (3.8).
//!
//! `MATCH (f)<-[m:HAS_MEMBER]-(forum) WHERE m.joinDate > $d`: the Expand read
//! every relationship with its whole property map, resolved and bound the
//! far node of each one, built a row, and only then did the Filter above drop
//! most of them. Two changes, both decided once per Expand from the plan:
//!
//! * **Projection** (`NAMIDB_REL_PROJECTION`, default on). A relationship
//!   variable the statement reads only as `r.key` (or by identity) is read
//!   with only those keys ([`EdgeProjection`]): the declared property streams
//!   it does not read are not fetched and no whole map is built per row. The
//!   same plan analysis that projects node bindings decides it
//!   (`optimize::projection_pushdown::required_node_properties`): any use of
//!   the variable as a whole (`RETURN r`, `properties(r)`, `keys(r)`,
//!   `r{.*}`, `type(r)`, `startNode(r)`, a comparison of `r`, a write, a
//!   subquery import) keeps every property, and so does a path binding or a
//!   variable-length list.
//! * **Prefilter** (`NAMIDB_REL_PREFILTER`, default on). The leading run of
//!   Filters right above a single-hop, non-OPTIONAL Expand whose predicates
//!   read the relationship only as `r.key` (with literals, parameters and
//!   deterministic functions; never `r._id`) is evaluated on each
//!   relationship as soon as it is read, before its far node is resolved.
//!   A relationship whose predicates are not all `true` is dropped there;
//!   one whose evaluation raises an error is kept, so the Filter, which stays
//!   in the plan and runs again on what is left, raises it as before. The
//!   pushed run is a prefix of the Filters, so no Filter below a pushed one
//!   could have raised an error on a dropped row. The predicates are those of
//!   [`EndpointPrefilter`] (the same compiled comparisons, `evaluate`
//!   otherwise), on a scratch binding holding exactly the relationship's
//!   values of the keys they read.
//!
//! Both only remove work the rows above would have thrown away, so answers,
//! their order and errors are those of 3.7. The routes that apply them: the
//! row Expand, the streamed pipeline, the fused expand aggregate and the
//! columnar aggregate; every other route reads relationships as before.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use namidb_core::Value;
use namidb_storage::read::{FilterCell, ProjectedNodeFilter};
use namidb_storage::{EdgeProjection, EdgeView};

use super::endpoint_prefilter::EndpointPrefilter;
use super::expr::Params;
use super::walker::EdgeReadMode;
use crate::parser::Expression;

/// Environment switch of the prefilter; `0` / `off` / `false` restores 3.7.
pub const REL_PREFILTER_ENV: &str = "NAMIDB_REL_PREFILTER";

/// Environment switch of the projection; `0` / `off` / `false` restores 3.7.
pub const REL_PROJECTION_ENV: &str = "NAMIDB_REL_PROJECTION";

thread_local! {
    static PREFILTER_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static PROJECTION_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether relationship predicates are decided on the adjacency read.
pub fn rel_prefilter_enabled() -> bool {
    if let Some(forced) = PREFILTER_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off(REL_PREFILTER_ENV))
}

/// Whether relationships are read with only the properties the statement
/// reads.
pub fn rel_projection_enabled() -> bool {
    if let Some(forced) = PROJECTION_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off(REL_PROJECTION_ENV))
}

/// Force the prefilter on or off for the calling thread (`None` restores the
/// process setting), for differential tests.
pub fn set_rel_prefilter_for_tests(enabled: Option<bool>) {
    PREFILTER_OVERRIDE.with(|cell| cell.set(enabled));
}

/// Force the projection on or off for the calling thread (`None` restores
/// the process setting), for differential tests.
pub fn set_rel_projection_for_tests(enabled: Option<bool>) {
    PROJECTION_OVERRIDE.with(|cell| cell.set(enabled));
}

static KEPT: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static PROJECTED: AtomicU64 = AtomicU64::new(0);

/// `(kept, dropped)`: relationships the prefilter decided since the process
/// started (`namidb_rel_prefilter_edges_total`).
pub fn rel_prefilter_counters() -> (u64, u64) {
    (
        KEPT.load(Ordering::Relaxed),
        DROPPED.load(Ordering::Relaxed),
    )
}

/// Expands that read their relationships projected since the process
/// started (`namidb_rel_projection_expands_total`).
pub fn rel_projection_expands() -> u64 {
    PROJECTED.load(Ordering::Relaxed)
}

/// What one Expand reads of its relationships: the kept properties and the
/// pushed predicates.
pub(crate) struct RelRead<'a> {
    projection: Option<EdgeProjection>,
    filter: Option<EndpointPrefilter<'a>>,
}

impl std::fmt::Debug for RelRead<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelRead")
            .field("projection", &self.projection)
            .field("filtered", &self.filter.is_some())
            .finish()
    }
}

impl<'a> RelRead<'a> {
    /// The relationship read of an Expand binding `rel_alias`, or `None` when
    /// it reads them as 3.7 did. `single_hop`: one hop, no path binding, no
    /// shortest-path mode (the variable is a relationship, not a list, and no
    /// path owns it). `keys`: the properties the statement reads of the
    /// variable (`None`: all of them, see `PlanRouting::rel_projection`).
    /// `predicates`: the Filters right above the Expand, innermost first.
    pub(crate) fn build(
        rel_alias: Option<&str>,
        single_hop: bool,
        optional: bool,
        mode: EdgeReadMode,
        keys: Option<&BTreeSet<String>>,
        predicates: &[&'a Expression],
        params: &'a Params,
    ) -> Option<Self> {
        let alias = rel_alias?;
        if mode != EdgeReadMode::Properties || !single_hop {
            return None;
        }
        let keys = keys.filter(|_| rel_projection_enabled());
        let projection = keys.map(|keys| EdgeProjection::new(keys.iter().cloned()));
        // An OPTIONAL hop pads a row whose relationships all fail, which
        // the Filter above may then keep (`r.x IS NULL`): never pushed.
        let filter = (rel_prefilter_enabled() && !optional && !predicates.is_empty())
            .then(|| EndpointPrefilter::build_for_rel(predicates, alias, keys, params))
            .flatten();
        if projection.is_none() && filter.is_none() {
            return None;
        }
        if projection.is_some() {
            PROJECTED.fetch_add(1, Ordering::Relaxed);
        }
        Some(Self { projection, filter })
    }

    /// The properties the read keeps (`None`: all of them).
    pub(crate) fn projection(&self) -> Option<&EdgeProjection> {
        self.projection.as_ref()
    }

    /// Whether `edge` may pass the pushed predicates (`true` without any, or
    /// when evaluating them raises an error).
    pub(crate) fn keeps(&self, edge: &EdgeView) -> bool {
        let Some(filter) = &self.filter else {
            return true;
        };
        let keys = filter.properties();
        let decided = match keys {
            [key] => {
                let cells = [FilterCell::Value(edge.properties.get(key))];
                filter
                    .decide(&cells)
                    .unwrap_or_else(|| filter.accepts(&[cells[0].to_value()]))
            }
            _ => {
                let cells: Vec<FilterCell<'_>> = keys
                    .iter()
                    .map(|key| FilterCell::Value(edge.properties.get(key)))
                    .collect();
                filter.decide(&cells).unwrap_or_else(|| {
                    let values: Vec<Option<Value>> =
                        cells.iter().map(|cell| cell.to_value()).collect();
                    filter.accepts(&values)
                })
            }
        };
        if decided {
            KEPT.fetch_add(1, Ordering::Relaxed);
        } else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
        decided
    }

    /// Drop the relationships of `edges` the pushed predicates refuse (the
    /// read already applied the projection).
    pub(crate) fn retain(&self, edges: &mut Vec<EdgeView>) {
        if self.filter.is_some() {
            edges.retain(|edge| self.keeps(edge));
        }
    }

    /// [`Self::retain`] for relationships read whole (an exact-pair probe):
    /// the projection is applied too.
    pub(crate) fn refine(&self, edges: &mut Vec<EdgeView>) {
        if let Some(projection) = &self.projection {
            for edge in edges.iter_mut() {
                projection.apply(&mut edge.properties);
            }
        }
        self.retain(edges);
    }
}

/// [`RelRead::retain`] when there is a read.
pub(crate) fn retain(rel: Option<&RelRead<'_>>, edges: &mut Vec<EdgeView>) {
    if let Some(rel) = rel {
        rel.retain(edges);
    }
}

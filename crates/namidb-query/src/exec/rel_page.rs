//! Late materialisation of a paged expansion (3.6).
//!
//! `MATCH (a {key: $x})-[r:R]->(b) RETURN b.p, r.q [ORDER BY ...] SKIP s
//! LIMIT n` used to hydrate the endpoint `b` of every row before `SKIP`
//! discarded all but `n` of them: 3,000 skipped relationships cost 3,000
//! node reads, the dominant cost of a deep page (each read a few dependent
//! object-store requests on a cold reader).
//!
//! Here the expansion binds `b` as an id-only stub (its existence and labels
//! are proven from the label sidecars, exactly like an unreferenced
//! endpoint), the window is chosen, and only the page's endpoints are
//! hydrated. With `ORDER BY`, keys over the relationship or the source are
//! evaluated as before (the relationship's properties come with the
//! adjacency read); keys over endpoint properties read only those properties
//! of each candidate, which are the only values kept until the page is
//! known. The rows, their order and the tie rule are those of the plain
//! path: the same expansion, the same top-k, the same SKIP, then the same
//! (projected) endpoint binding.
//!
//! `NAMIDB_REL_PAGE_LATE=0` restores the 3.5.5 path.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use namidb_core::id::NodeId;
use namidb_storage::Snapshot;

use super::expr::Params;
use super::row::Row;
use super::traversal_work::{self, Switch};
use super::value::{NodeValue, RuntimeValue};
use super::walker::{
    bounded_topk, collect_referenced_variables, execute_capped, execute_inner_with_routing,
    filter_property_projection, projected_node, row_count_as_usize, row_window_bound, sort_rows,
    ExecError, PlanRouting,
};
use crate::parser::{Expression, ExpressionKind};
use crate::plan::logical::{LogicalPlan, OrderKey};
use crate::plan::ShortestMode;

/// Endpoints whose sort-key properties one batch reads.
const KEY_READ_CHUNK: usize = 4_096;

/// Fewest candidates whose endpoint sort keys may be read by a column scan.
const KEY_SCAN_MIN_CANDIDATES: usize = 64;

/// Endpoint sort keys are read by a column-only scan of the target label
/// when the label holds at most this many nodes per candidate; otherwise by
/// point reads (one record read per candidate). `NAMIDB_REL_PAGE_KEY_SCAN_RATIO`,
/// `0` = always point reads.
fn key_scan_ratio() -> u64 {
    static VALUE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("NAMIDB_REL_PAGE_KEY_SCAN_RATIO")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(64)
    })
}

/// Whether `expr` is a plain scalar expression: no pattern or subquery
/// form, no local scope. Anything else is not admitted here.
fn plain(expr: &Expression) -> bool {
    match &expr.kind {
        ExpressionKind::Literal(_) | ExpressionKind::Variable(_) | ExpressionKind::Parameter(_) => {
            true
        }
        ExpressionKind::Property(access) => plain(&access.target),
        ExpressionKind::Index { target, index } => plain(target) && plain(index),
        ExpressionKind::Range { target, from, to } => {
            plain(target) && from.as_deref().is_none_or(plain) && to.as_deref().is_none_or(plain)
        }
        ExpressionKind::Unary { expr, .. } | ExpressionKind::IsNull { expr, .. } => plain(expr),
        ExpressionKind::Binary { left, right, .. } => plain(left) && plain(right),
        ExpressionKind::In { item, list } => plain(item) && plain(list),
        ExpressionKind::StringTest {
            target, pattern, ..
        } => plain(target) && plain(pattern),
        ExpressionKind::FunctionCall { args, .. } => args.iter().all(plain),
        ExpressionKind::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            scrutinee.as_deref().is_none_or(plain)
                && branches.iter().all(|b| plain(&b.when) && plain(&b.then))
                && otherwise.as_deref().is_none_or(plain)
        }
        ExpressionKind::List(items) => items.iter().all(plain),
        ExpressionKind::Map(map) => map.entries.iter().all(|(_, v)| plain(v)),
        _ => false,
    }
}

/// Whether `expr` reads nothing of `alias` (and is plain).
fn ignores(expr: &Expression, alias: &str) -> bool {
    if !plain(expr) {
        return false;
    }
    let mut refs = BTreeSet::new();
    collect_referenced_variables(expr, &mut refs);
    !refs.contains(alias)
}

/// The paged-expansion shape: `TopN` directly over `Filter*` over a single,
/// plain hop whose endpoint the plain path would hydrate.
struct PageShape<'a> {
    target_alias: &'a str,
    target_labels: &'a [String],
    /// Endpoint properties the sort keys read.
    key_properties: BTreeSet<String>,
}

fn page_shape<'a>(input: &'a LogicalPlan, keys: &[OrderKey]) -> Option<PageShape<'a>> {
    let mut node = input;
    let mut filters: Vec<&Expression> = Vec::new();
    while let LogicalPlan::Filter { input, predicate } = node {
        filters.push(predicate);
        node = input;
    }
    let LogicalPlan::Expand {
        input: expand_input,
        target_alias,
        target_labels,
        length: None,
        optional: false,
        back_reference: false,
        shortest: ShortestMode::None,
        path_binding: None,
        ..
    } = node
    else {
        return None;
    };
    if !filters.iter().all(|f| ignores(f, target_alias)) {
        return None;
    }
    // The stub routing applies to the whole input: an earlier clause that
    // binds an expansion target of the same name (dropped by a WITH) must
    // keep its own binding.
    if binds_expand_target(expand_input, target_alias) {
        return None;
    }
    let mut key_properties = BTreeSet::new();
    for key in keys {
        if ignores(&key.expression, target_alias) {
            continue;
        }
        key_properties.extend(filter_property_projection(&key.expression, target_alias)?);
    }
    Some(PageShape {
        target_alias,
        target_labels,
        key_properties,
    })
}

fn binds_expand_target(plan: &LogicalPlan, alias: &str) -> bool {
    if let LogicalPlan::Expand { target_alias, .. } = plan {
        if target_alias == alias {
            return true;
        }
    }
    plan.children()
        .into_iter()
        .any(|child| binds_expand_target(child, alias))
}

fn stub_id(row: &Row, alias: &str) -> Option<NodeId> {
    match row.get(alias) {
        Some(RuntimeValue::Node(n)) => Some(n.id),
        _ => None,
    }
}

/// Distinct endpoint ids of `rows`, in first-seen order.
fn distinct_ids(rows: &[Row], alias: &str) -> Vec<NodeId> {
    let mut seen = std::collections::HashSet::new();
    rows.iter()
        .filter_map(|row| stub_id(row, alias))
        .filter(|id| seen.insert(*id))
        .collect()
}

/// Run `TopN { keys, skip, limit }` over `input` with late endpoint
/// hydration, or `None` when the shape does not qualify (the caller runs the
/// plain path). See the module documentation.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn try_late_page(
    input: &LogicalPlan,
    keys: &[OrderKey],
    skip: u64,
    limit: u64,
    snapshot: &Snapshot<'_>,
    params: &Params,
    outer: Option<&Row>,
    routing: &PlanRouting,
) -> Result<Option<Vec<Row>>, ExecError> {
    if !traversal_work::enabled(Switch::RelPageLate) {
        return Ok(None);
    }
    // Without ORDER BY only SKIP has rows to spare (a LIMIT alone already
    // stops the expansion at the page); with ORDER BY every candidate is
    // read for its keys, so any finite window qualifies.
    let worthwhile = if keys.is_empty() {
        skip > 0
    } else {
        skip > 0 || limit != u64::MAX
    };
    if !worthwhile {
        return Ok(None);
    }
    let Some(shape) = page_shape(input, keys) else {
        return Ok(None);
    };
    let target = shape.target_alias;
    // `None`: the plain path already binds the endpoint as a stub (nothing
    // to save), or a later operator reads its labels off the row.
    let Some(stub_routing) = routing.with_stub_target(target) else {
        return Ok(None);
    };

    let mut rows = if keys.is_empty() && limit != u64::MAX {
        execute_capped(
            input,
            snapshot,
            params,
            outer,
            &stub_routing,
            row_window_bound(skip, limit),
        )
        .await?
    } else {
        execute_inner_with_routing(input, snapshot, params, outer, &stub_routing).await?
    };
    let candidates = rows.len();

    if !keys.is_empty() {
        if !shape.key_properties.is_empty() {
            // Bind each endpoint with only the properties the keys read.
            let ids = distinct_ids(&rows, target);
            let mut keyed: HashMap<NodeId, NodeValue> = HashMap::with_capacity(ids.len());
            // A large share of a labelled endpoint's label: read the key
            // columns of the label instead of one record per candidate.
            let ratio = key_scan_ratio();
            let scan_label = shape
                .target_labels
                .iter()
                .map(|label| (snapshot.label_population_estimate(label), label))
                .min();
            if let Some((population, label)) = scan_label {
                if ratio > 0
                    && ids.len() >= KEY_SCAN_MIN_CANDIDATES
                    && population <= (ids.len() as u64).saturating_mul(ratio)
                {
                    let wanted: std::collections::HashSet<NodeId> = ids.iter().copied().collect();
                    let columns: Vec<String> = shape.key_properties.iter().cloned().collect();
                    let mut probe = crate::exec::limits::DeadlineProbe::new();
                    snapshot
                        .visit_label_with_projection::<_, ExecError>(label, &columns, |view| {
                            probe.tick()?;
                            if wanted.contains(&view.id) {
                                keyed.insert(
                                    view.id,
                                    NodeValue::from_owned_projected(
                                        view,
                                        Some(&shape.key_properties),
                                    ),
                                );
                            }
                            Ok(())
                        })
                        .await?;
                    traversal_work::record_page_key_scan();
                }
            }
            // Whatever the scan did not settle is read by id.
            let ids: Vec<NodeId> = ids
                .into_iter()
                .filter(|id| !keyed.contains_key(id))
                .collect();
            traversal_work::record_page_key_reads(ids.len());
            for chunk in ids.chunks(KEY_READ_CHUNK) {
                crate::exec::limits::check_deadline()?;
                // 3.7: only the sort and filter keys are read.
                let views = snapshot
                    .batch_lookup_nodes_projected(chunk, &shape.key_properties)
                    .await?;
                for (id, view) in chunk.iter().zip(views) {
                    // Proven to exist by the expansion; a disagreement falls
                    // back to the plain path.
                    let Some(view) = view else {
                        return Ok(None);
                    };
                    keyed.insert(
                        *id,
                        NodeValue::from_owned_projected(view, Some(&shape.key_properties)),
                    );
                }
            }
            for row in &mut rows {
                if let Some(id) = stub_id(row, target) {
                    let node = keyed[&id].clone();
                    row.set(target.to_string(), RuntimeValue::Node(Arc::new(node)));
                }
            }
        }
        // The plain path's ordering, verbatim.
        let bound = row_count_as_usize(skip).saturating_add(if limit == u64::MAX {
            usize::MAX
        } else {
            row_count_as_usize(limit)
        });
        if bound != usize::MAX && bound < rows.len() {
            rows = bounded_topk(rows, keys, params, bound)?;
        } else {
            sort_rows(&mut rows, keys, params)?;
        }
    }

    let skip = row_count_as_usize(skip);
    let take = if limit == u64::MAX {
        usize::MAX
    } else {
        row_count_as_usize(limit)
    };
    let mut page: Vec<Row> = rows.into_iter().skip(skip).take(take).collect();

    // Hydrate the page's endpoints, bound exactly as the plain path binds
    // them.
    let ids = distinct_ids(&page, target);
    let keep = routing.target_projection(target, None);
    let mut views: HashMap<NodeId, namidb_storage::NodeView> = HashMap::with_capacity(ids.len());
    for chunk in ids.chunks(KEY_READ_CHUNK) {
        crate::exec::limits::check_deadline()?;
        // 3.7: a projected binding reads only the properties it keeps.
        let fetched = match keep {
            Some(keep) => snapshot.batch_lookup_nodes_projected(chunk, keep).await?,
            None => snapshot.batch_lookup_nodes("", chunk).await?,
        };
        for (id, view) in chunk.iter().zip(fetched) {
            let Some(view) = view else {
                return Ok(None);
            };
            views.insert(*id, view);
        }
    }
    for row in &mut page {
        if let Some(id) = stub_id(row, target) {
            let value = projected_node(views[&id].clone(), keep);
            row.set(target.to_string(), value);
        }
    }
    traversal_work::record_page_late(candidates.saturating_sub(page.len()), ids.len());
    Ok(Some(page))
}

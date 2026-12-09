//! Late-hydrated `TopN` over a label scan (3.6).
//!
//! `MATCH (a:L) [WHERE ...] RETURN a ORDER BY a.k SKIP s LIMIT l` used to materialise every node of the label (every column when
//! the whole node is returned) and only then keep the `s + l` best rows. Here
//! the label is read for the sort-key columns only, a heap bounded by
//! `s + l` keeps `(key values, scan position, node id)`, and only the `l`
//! rows of the requested window are hydrated (or none, when the returned
//! columns are all in the slim scan). Any key expression and any direction
//! qualifies as long as it reads the scanned alias only through property
//! access or `id(a)`; a residual `WHERE` the scan could not take (one that
//! compares with a parameter, say) is evaluated on the slim rows under the
//! same rule.
//!
//! Exactness: rows are visited in the same order the projected label scan
//! returns them (the scan the plain path runs, with a narrower column set),
//! and ties break by that position exactly as the plain bounded top-k does,
//! so the window is the plain path's window. With no pushed predicates the
//! label is streamed (`Snapshot::visit_label_with_projection`) and never
//! materialised; with predicates the slim scan is materialised (key and
//! predicate columns only) and consumed.
//!
//! The scan's row cap does not apply to the visited rows (they are not kept);
//! the operator's output is at most `l` rows. `NAMIDB_LATE_TOPN=legacy`
//! restores the 3.5.4 materialising path.

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap};
use std::sync::{Arc, OnceLock};

use namidb_core::id::NodeId;
use namidb_storage::row_route::{record_row, RowRoute};
use namidb_storage::{NodeView, Snapshot};

use super::expr::{evaluate, order_for_sort, Params};
use super::memory::{estimate_values_bytes, GrowthMeter};
use super::row::Row;
use super::value::{NodeValue, RuntimeValue};
use super::walker::ExecError;
use crate::parser::{Expression, ExpressionKind, OrderDirection};
use crate::plan::logical::{LogicalPlan, OrderKey};

/// Environment switch; `legacy` / `0` / `off` / `false` disables the path.
pub const LATE_TOPN_ENV: &str = "NAMIDB_LATE_TOPN";

thread_local! {
    static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

fn parse(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|raw| raw.trim().to_ascii_lowercase()).as_deref(),
        Some("legacy" | "0" | "off" | "false" | "3.5.4")
    )
}

/// Whether the late-hydrated TopN is on for this thread.
pub fn late_topn_enabled() -> bool {
    if let Some(forced) = OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse(std::env::var(LATE_TOPN_ENV).ok().as_deref()))
}

/// Force the late-hydrated TopN on or off for the calling thread (`None`
/// restores the process setting), for differential tests.
pub fn set_late_topn_for_tests(enabled: Option<bool>) {
    OVERRIDE.with(|cell| cell.set(enabled));
}

/// Collect the property keys `expr` reads from `alias` into `cols`. `false`
/// when `expr` reads `alias` as a whole (other than `id(alias)`), reads any
/// other binding, or holds a form whose reads are not visible.
fn key_columns(expr: &Expression, alias: &str, cols: &mut BTreeSet<String>) -> bool {
    match &expr.kind {
        ExpressionKind::Variable(_) => false,
        ExpressionKind::Literal(_) | ExpressionKind::Parameter(_) => true,
        ExpressionKind::Property(pa) => match &pa.target.kind {
            ExpressionKind::Variable(v) if v.name == alias => {
                cols.insert(pa.key.name.clone());
                true
            }
            _ => key_columns(&pa.target, alias, cols),
        },
        ExpressionKind::FunctionCall { name, args, .. }
            if args.len() == 1
                && name.joined().eq_ignore_ascii_case("id")
                && matches!(&args[0].kind, ExpressionKind::Variable(v) if v.name == alias) =>
        {
            true
        }
        ExpressionKind::Index { target, index } => {
            key_columns(target, alias, cols) && key_columns(index, alias, cols)
        }
        ExpressionKind::Range { target, from, to } => {
            key_columns(target, alias, cols)
                && from.as_deref().is_none_or(|e| key_columns(e, alias, cols))
                && to.as_deref().is_none_or(|e| key_columns(e, alias, cols))
        }
        ExpressionKind::Unary { expr, .. } | ExpressionKind::IsNull { expr, .. } => {
            key_columns(expr, alias, cols)
        }
        ExpressionKind::Binary { left, right, .. } => {
            key_columns(left, alias, cols) && key_columns(right, alias, cols)
        }
        ExpressionKind::In { item, list } => {
            key_columns(item, alias, cols) && key_columns(list, alias, cols)
        }
        ExpressionKind::StringTest {
            target, pattern, ..
        } => key_columns(target, alias, cols) && key_columns(pattern, alias, cols),
        ExpressionKind::FunctionCall { name, args, .. } => {
            // Non-deterministic functions would see a different call count
            // than the plain path; keep them there.
            !is_volatile(&name.joined()) && args.iter().all(|arg| key_columns(arg, alias, cols))
        }
        ExpressionKind::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            scrutinee
                .as_deref()
                .is_none_or(|e| key_columns(e, alias, cols))
                && branches
                    .iter()
                    .all(|b| key_columns(&b.when, alias, cols) && key_columns(&b.then, alias, cols))
                && otherwise
                    .as_deref()
                    .is_none_or(|e| key_columns(e, alias, cols))
        }
        ExpressionKind::List(items) => items.iter().all(|e| key_columns(e, alias, cols)),
        ExpressionKind::Map(map) => map.entries.iter().all(|(_, v)| key_columns(v, alias, cols)),
        // Loop bodies bind their own names; keep them on the plain path.
        ExpressionKind::Reduce(_)
        | ExpressionKind::Quantifier(_)
        | ExpressionKind::ListComprehension(_)
        | ExpressionKind::Exists(_)
        | ExpressionKind::ExistsSubquery(_)
        | ExpressionKind::Subquery(_)
        | ExpressionKind::PatternComprehension(_)
        | ExpressionKind::Star => false,
    }
}

fn is_volatile(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "rand" | "randomuuid" | "timestamp" | "datetime" | "localdatetime" | "date" | "time"
    ) || lower.starts_with("datetime.")
        || lower.starts_with("date.")
}

/// Heap element: key values, scan position, node id and (when the window is
/// answered from the slim scan) the slim node itself.
struct LateItem {
    vals: Vec<RuntimeValue>,
    pos: usize,
    id: NodeId,
    node: Option<NodeValue>,
    descs: Arc<[bool]>,
}

impl Ord for LateItem {
    fn cmp(&self, other: &Self) -> Ordering {
        for (i, &desc) in self.descs.iter().enumerate() {
            let o = order_for_sort(&self.vals[i], &other.vals[i], desc);
            if o != Ordering::Equal {
                return o;
            }
        }
        self.pos.cmp(&other.pos)
    }
}
impl PartialOrd for LateItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for LateItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for LateItem {}

/// Fixed per-item overhead charged on top of the key values.
const ITEM_OVERHEAD: usize = std::mem::size_of::<LateItem>() + 32;

struct Collector<'a> {
    alias: &'a str,
    keys: &'a [OrderKey],
    filter: Option<&'a Expression>,
    params: &'a Params,
    bound: usize,
    keep_node: bool,
    descs: Arc<[bool]>,
    heap: BinaryHeap<LateItem>,
    pos: usize,
    meter: GrowthMeter,
    guard: super::limits::DeadlineProbe,
}

impl Collector<'_> {
    fn push(&mut self, view: NodeView) -> Result<(), ExecError> {
        self.guard.tick()?;
        let pos = self.pos;
        self.pos += 1;
        let id = view.id;
        let row = Row::new().with(
            self.alias,
            RuntimeValue::Node(Arc::new(NodeValue::from(view))),
        );
        if let Some(predicate) = self.filter {
            if evaluate(predicate, &row, self.params)?.as_bool() != Some(true) {
                return Ok(());
            }
        }
        let mut vals = Vec::with_capacity(self.keys.len());
        for k in self.keys {
            vals.push(evaluate(&k.expression, &row, self.params)?);
        }
        let full = self.heap.len() >= self.bound;
        if full {
            // Cheap reject before building the item.
            let worst = self.heap.peek().expect("positive bound keeps a heap item");
            let mut ord = Ordering::Equal;
            for (i, &desc) in self.descs.iter().enumerate() {
                ord = order_for_sort(&vals[i], &worst.vals[i], desc);
                if ord != Ordering::Equal {
                    break;
                }
            }
            // Equal keys: the newcomer has a later position, so it loses.
            if ord != Ordering::Less {
                return Ok(());
            }
        }
        let node = if self.keep_node {
            let mut row = row;
            match row.bindings.remove(self.alias) {
                Some(RuntimeValue::Node(node)) => Some(Arc::unwrap_or_clone(node)),
                _ => None,
            }
        } else {
            None
        };
        let item = LateItem {
            vals,
            pos,
            id,
            node,
            descs: self.descs.clone(),
        };
        if full {
            self.heap.pop();
        } else if self.meter.active() {
            let mut bytes = ITEM_OVERHEAD.saturating_add(estimate_values_bytes(&item.vals));
            if let Some(node) = &item.node {
                bytes = bytes.saturating_add(super::memory::node_heap(node));
            }
            self.meter.add(bytes)?;
        }
        self.heap.push(item);
        Ok(())
    }
}

/// The late-hydrated TopN for `TopN(NodeScan)`; `None` when the shape does
/// not apply (the caller runs the plain path). Returns the window with SKIP
/// applied.
pub(crate) async fn try_late_hydrated_topn(
    input: &LogicalPlan,
    keys: &[OrderKey],
    snapshot: &Snapshot<'_>,
    params: &Params,
    skip: usize,
    limit: usize,
    row_label_aliases: &BTreeSet<String>,
) -> Result<Option<Vec<Row>>, ExecError> {
    if keys.is_empty() || !late_topn_enabled() {
        return Ok(None);
    }
    // A residual filter over the scan (a predicate the scan could not take,
    // such as one comparing with a parameter) is evaluated on the slim rows.
    let (scan, filter) = match input {
        LogicalPlan::Filter { input, predicate } => (input.as_ref(), Some(predicate)),
        other => (other, None),
    };
    let LogicalPlan::NodeScan {
        label: Some(label),
        alias,
        predicates,
        projection,
    } = scan
    else {
        return Ok(None);
    };
    let bound = skip.saturating_add(limit);
    if bound == 0 || bound == usize::MAX {
        return Ok(None);
    }
    let mut key_cols = BTreeSet::new();
    if !keys
        .iter()
        .all(|k| key_columns(&k.expression, alias, &mut key_cols))
    {
        return Ok(None);
    }
    if filter.is_some_and(|predicate| !key_columns(predicate, alias, &mut key_cols)) {
        return Ok(None);
    }
    // The slim scan reads the key (and residual filter) columns; when the
    // returned columns are a subset of them, the kept slim nodes answer the
    // window directly (the label set comes from the scan, as a projected
    // NodeScan's does).
    let answer_from_scan = projection
        .as_ref()
        .is_some_and(|cols| cols.iter().all(|col| key_cols.contains(col)))
        && !row_label_aliases.contains(alias.as_str());
    // A projection already as slim as the key columns gains only streaming
    // over the plain path; that is still worth it (no materialised label).
    let scan_cols: Vec<String> = key_cols.into_iter().collect();
    let descs: Arc<[bool]> = keys
        .iter()
        .map(|k| matches!(k.direction, OrderDirection::Desc))
        .collect();
    let mut collector = Collector {
        alias,
        keys,
        filter,
        params,
        bound,
        keep_node: answer_from_scan,
        descs,
        heap: BinaryHeap::with_capacity(bound.min(4096)),
        pos: 0,
        meter: GrowthMeter::new(),
        guard: super::limits::DeadlineProbe::new(),
    };
    if predicates.is_empty() {
        snapshot
            .visit_label_with_projection::<_, ExecError>(label, &scan_cols, |view| {
                collector.push(view)
            })
            .await?;
    } else {
        // Predicate columns are decoded by the scan itself and trimmed back
        // to `scan_cols` after evaluation.
        let views = super::walker::scan_node_views(
            snapshot,
            Some(label.as_str()),
            predicates,
            Some(scan_cols.as_slice()),
            None,
        )
        .await?;
        for view in views {
            collector.push(view)?;
        }
    }
    let mut items = collector.heap.into_vec();
    items.sort();
    if skip >= items.len() {
        record_row(RowRoute::LateTopN);
        return Ok(Some(Vec::new()));
    }
    let window: Vec<LateItem> = items.into_iter().skip(skip).collect();
    let mut rows = Vec::with_capacity(window.len());
    if answer_from_scan {
        for item in window {
            let Some(mut node) = item.node else {
                return Ok(None);
            };
            if let Some(cols) = projection {
                node.properties
                    .retain(|key, _| cols.iter().any(|col| col == key));
            }
            rows.push(Row::new().with(alias.clone(), RuntimeValue::Node(Arc::new(node))));
        }
    } else {
        let ids: Vec<NodeId> = window.iter().map(|item| item.id).collect();
        let views = snapshot.batch_lookup_nodes(label, &ids).await?;
        for view in views {
            // The scan saw this id live in the same snapshot; a missing view
            // means the shape is not what we assumed: take the plain path.
            let Some(view) = view else {
                return Ok(None);
            };
            let mut node = NodeValue::from(view);
            if let Some(cols) = projection {
                node.properties
                    .retain(|key, _| cols.iter().any(|col| col == key));
            }
            rows.push(Row::new().with(alias.clone(), RuntimeValue::Node(Arc::new(node))));
        }
    }
    record_row(RowRoute::LateTopN);
    Ok(Some(rows))
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn env_values() {
        assert!(parse(None));
        assert!(parse(Some("on")));
        assert!(!parse(Some("legacy")));
        assert!(!parse(Some(" Off ")));
    }
}

//! `CALL algo.nodeSimilarity({...}) YIELD node1, node2, similarity`.
//!
//! Compares nodes by the sets of neighbours they reach over the projected
//! relationships (Neo4j GDS Node Similarity): Jaccard
//! `|A ∩ B| / |A ∪ B|` or overlap `|A ∩ B| / min(|A|, |B|)`.
//!
//! Two forms:
//!
//! - **All pairs** (no `nodes`): every node with at least `degreeCutoff`
//!   projected neighbours (optionally only nodes with a `sourceLabel`) is
//!   compared with every other such node sharing a neighbour, and keeps its
//!   `topK` most similar ones (GDS semantics: one row per `(node1, node2)`,
//!   both directions appear when each is in the other's top K). `topN`
//!   limits the whole result to the N most similar pairs.
//! - **Pairwise** (`nodes: [...]`): only the listed nodes, every unordered
//!   pair once (`node1` before `node2` in list order); their neighbourhoods
//!   are read by adjacency lookups, with no scan of the relationship type.
//!
//! Options (camelCase as in GDS; snake_case spellings are accepted too):
//! `edge_types` (default: every observed type), `direction` (`natural`:
//! neighbours are the targets of outgoing relationships; `reverse`;
//! `undirected`), `sourceLabel`, `neighborLabel` (string or list), `topK`
//! (default 10), `topN` (default 0 = no limit), `similarityCutoff` (default
//! `1e-42`: only pairs that share a neighbour), `degreeCutoff` (default 1),
//! `upperDegreeCutoff`, `similarityMetric` (`'JACCARD'` default or
//! `'OVERLAP'`), `nodes`.
//!
//! **Bounds.** The adjacency, the inverted index and the results are
//! charged to the query's memory budget as they grow and to the procedure's
//! own cap (`NAMIDB_ALGO_NODE_SIMILARITY_MAX_BYTES`, default 512 MiB, `0`
//! disables it), failing with the typed memory-limit error. The relationship
//! type is read with the batched edge cursor, never materialised whole. Every
//! inner step ticks the query deadline / cancel probe, and the number of
//! rows obeys the server's row cap.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::Arc;

use namidb_core::id::NodeId;
use namidb_storage::Snapshot;

use super::{
    evaluate, neighbours_of_any, node_runtime, proc_unsupported, project_proc_rows, AlgoDirection,
    EdgeReadMode, ExecError, Params, Row, RuntimeValue,
};
use crate::exec::memory::{GrowthMeter, QueryMemoryExceeded, QueryMemoryScope};
use crate::parser::{Expression, RelationshipDirection};

const PROC: &str = "algo.nodeSimilarity";
const COLUMNS: [&str; 3] = ["node1", "node2", "similarity"];

/// Edges read per cursor batch.
const EDGE_BATCH: usize = 4096;
/// Bytes charged per kept output pair: the pair while collected plus the
/// row of two id-only nodes and a float it becomes.
const PAIR_BYTES: usize = 320;
/// Bytes charged per interned node id (map entry + reverse vector slot).
const INTERN_BYTES: usize = 48;
/// Bytes charged per neighbour list (the `Vec` header) of an owner.
const LIST_BYTES: usize = 32;
/// Bytes charged per hash-set member of a label filter.
const SET_BYTES: usize = 40;

static CALLS: AtomicU64 = AtomicU64::new(0);
static MEMORY_STOPS: AtomicU64 = AtomicU64::new(0);

/// `(calls, calls stopped by a memory limit)` since start, for metrics.
pub fn counters() -> (u64, u64) {
    (
        CALLS.load(AtomicOrdering::Relaxed),
        MEMORY_STOPS.load(AtomicOrdering::Relaxed),
    )
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Metric {
    Jaccard,
    Overlap,
}

impl Metric {
    fn score(self, shared: usize, left: usize, right: usize) -> f64 {
        match self {
            Metric::Jaccard => {
                let union = left + right - shared;
                if union == 0 {
                    0.0
                } else {
                    shared as f64 / union as f64
                }
            }
            Metric::Overlap => {
                let smaller = left.min(right);
                if smaller == 0 {
                    0.0
                } else {
                    shared as f64 / smaller as f64
                }
            }
        }
    }
}

struct Options {
    edge_types: Option<Vec<String>>,
    direction: AlgoDirection,
    source_labels: Option<Vec<String>>,
    neighbor_labels: Option<Vec<String>>,
    top_k: usize,
    top_k_given: bool,
    top_n: usize,
    cutoff: f64,
    degree_cutoff: usize,
    upper_degree_cutoff: usize,
    metric: Metric,
    nodes: Option<Vec<NodeId>>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            edge_types: None,
            direction: AlgoDirection::Natural,
            source_labels: None,
            neighbor_labels: None,
            top_k: 10,
            top_k_given: false,
            top_n: 0,
            cutoff: 1e-42,
            degree_cutoff: 1,
            upper_degree_cutoff: usize::MAX,
            metric: Metric::Jaccard,
            nodes: None,
        }
    }
}

fn bad(msg: impl std::fmt::Display) -> ExecError {
    proc_unsupported(format!("{PROC} {msg}"))
}

fn labels_value(key: &str, value: &RuntimeValue) -> Result<Vec<String>, ExecError> {
    match value {
        RuntimeValue::String(s) => Ok(vec![s.clone()]),
        RuntimeValue::List(items) if !items.is_empty() => items
            .iter()
            .map(|item| match item {
                RuntimeValue::String(s) => Ok(s.clone()),
                _ => Err(bad(format_args!(
                    "`{key}` must be a label or a list of labels"
                ))),
            })
            .collect(),
        _ => Err(bad(format_args!(
            "`{key}` must be a label or a non-empty list of labels"
        ))),
    }
}

fn count_value(key: &str, value: &RuntimeValue, min: usize) -> Result<usize, ExecError> {
    match value {
        RuntimeValue::Integer(n) if *n >= min as i64 => Ok(*n as usize),
        _ => Err(bad(format_args!("`{key}` must be an integer >= {min}"))),
    }
}

fn parse_options(args: &[Expression], params: &Params) -> Result<Options, ExecError> {
    let mut options = Options::default();
    let map = match args {
        [] => return Ok(options),
        [arg] => match evaluate(arg, &Row::new(), params)? {
            RuntimeValue::Map(map) => map,
            _ => {
                return Err(bad(
                    "expects a single map argument, e.g. {edge_types: ['R'], topK: 10}",
                ));
            }
        },
        _ => return Err(bad("takes at most one (map) argument")),
    };
    for (key, value) in &map {
        let normalized: String = key
            .chars()
            .filter(|c| *c != '_')
            .flat_map(char::to_lowercase)
            .collect();
        // A null parameter means "not given", like an omitted key.
        if matches!(value, RuntimeValue::Null) {
            continue;
        }
        match normalized.as_str() {
            "edgetypes" | "relationshiptypes" => {
                options.edge_types = Some(labels_value(key, value)?);
            }
            "direction" | "orientation" => {
                let RuntimeValue::String(s) = value else {
                    return Err(bad(
                        "`direction` must be 'natural', 'reverse' or 'undirected'",
                    ));
                };
                options.direction = match s.to_ascii_lowercase().as_str() {
                    "natural" | "outgoing" => AlgoDirection::Natural,
                    "reverse" | "incoming" => AlgoDirection::Reverse,
                    "undirected" | "both" => AlgoDirection::Undirected,
                    _ => {
                        return Err(bad(
                            "`direction` must be 'natural', 'reverse' or 'undirected'",
                        ))
                    }
                };
            }
            "sourcelabel" | "sourcelabels" => {
                options.source_labels = Some(labels_value(key, value)?);
            }
            "neighborlabel" | "neighborlabels" | "neighbourlabel" | "neighbourlabels"
            | "targetlabel" | "targetlabels" => {
                options.neighbor_labels = Some(labels_value(key, value)?);
            }
            "topk" => {
                options.top_k = count_value(key, value, 1)?;
                options.top_k_given = true;
            }
            "topn" => options.top_n = count_value(key, value, 0)?,
            "degreecutoff" => options.degree_cutoff = count_value(key, value, 0)?,
            "upperdegreecutoff" => options.upper_degree_cutoff = count_value(key, value, 1)?,
            "similaritycutoff" => {
                options.cutoff = match value {
                    RuntimeValue::Float(x) if (0.0..=1.0).contains(x) => *x,
                    RuntimeValue::Integer(x) if (0..=1).contains(x) => *x as f64,
                    _ => return Err(bad("`similarityCutoff` must be a number in [0, 1]")),
                };
            }
            "similaritymetric" | "metric" => {
                let RuntimeValue::String(s) = value else {
                    return Err(bad("`similarityMetric` must be 'JACCARD' or 'OVERLAP'"));
                };
                options.metric = match s.to_ascii_lowercase().as_str() {
                    "jaccard" => Metric::Jaccard,
                    "overlap" => Metric::Overlap,
                    _ => return Err(bad("`similarityMetric` must be 'JACCARD' or 'OVERLAP'")),
                };
            }
            "nodes" => {
                let RuntimeValue::List(items) = value else {
                    return Err(bad("`nodes` must be a list of nodes or node-id strings"));
                };
                let mut seen = HashSet::new();
                let mut nodes = Vec::with_capacity(items.len());
                for item in items {
                    let id = match item {
                        RuntimeValue::Node(node) => node.id,
                        RuntimeValue::String(s) => s.parse::<NodeId>().map_err(|_| {
                            bad(format_args!("`nodes` entry is not a valid node id: {s}"))
                        })?,
                        _ => return Err(bad("`nodes` must be a list of nodes or node-id strings")),
                    };
                    if seen.insert(id) {
                        nodes.push(id);
                    }
                }
                options.nodes = Some(nodes);
            }
            _ => {
                return Err(bad(format_args!(
                    "has no option `{key}` (expected edge_types, direction, sourceLabel, \
                     neighborLabel, topK, topN, similarityCutoff, degreeCutoff, \
                     upperDegreeCutoff, similarityMetric, nodes)"
                )));
            }
        }
    }
    if options.upper_degree_cutoff < options.degree_cutoff {
        return Err(bad("`upperDegreeCutoff` must be >= `degreeCutoff`"));
    }
    if options.nodes.is_some() {
        if options.top_k_given {
            return Err(bad(
                "`topK` applies to the all-pairs form; limit a `nodes` list with `topN`",
            ));
        }
        if options.source_labels.is_some() {
            return Err(bad("`sourceLabel` and `nodes` cannot be combined"));
        }
    }
    Ok(options)
}

/// The procedure's memory account: the query budget (via [`GrowthMeter`])
/// and the procedure's own cap.
struct Account {
    meter: GrowthMeter,
    bytes: usize,
    cap: usize,
}

impl Account {
    fn new() -> Self {
        let cap = match std::env::var("NAMIDB_ALGO_NODE_SIMILARITY_MAX_BYTES") {
            Ok(raw) => match raw.trim().parse::<usize>() {
                Ok(0) => usize::MAX,
                Ok(n) => n,
                Err(_) => DEFAULT_CAP,
            },
            Err(_) => DEFAULT_CAP,
        };
        Self {
            meter: GrowthMeter::new(),
            bytes: 0,
            cap,
        }
    }

    fn add(&mut self, bytes: usize) -> Result<(), ExecError> {
        self.bytes = self.bytes.saturating_add(bytes);
        if self.bytes > self.cap {
            return Err(ExecError::MemoryLimit(QueryMemoryExceeded {
                scope: QueryMemoryScope::Query,
                required_bytes: self.bytes,
                limit_bytes: self.cap,
                operator: Some("NodeSimilarity"),
                rows: None,
            }));
        }
        self.meter.add(bytes)
    }

    fn release(&mut self, bytes: usize) {
        self.bytes = self.bytes.saturating_sub(bytes);
        self.meter.release(bytes);
    }
}

const DEFAULT_CAP: usize = 512 * 1024 * 1024;

/// Total order on similarities (all finite, in `[0, 1]`).
#[derive(Clone, Copy, PartialEq)]
struct Score(f64);
impl Eq for Score {}
impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Score {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// "Better is greater": higher similarity, then the smaller node ids.
type PairKey = (Score, Reverse<NodeId>, Reverse<NodeId>);

/// Keep the `limit` best pairs.
struct Best {
    limit: usize,
    heap: BinaryHeap<Reverse<PairKey>>,
}

impl Best {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            heap: BinaryHeap::new(),
        }
    }

    /// Offer one pair; returns `true` when the kept set grew by one.
    fn offer(&mut self, key: PairKey) -> bool {
        if self.heap.len() < self.limit {
            self.heap.push(Reverse(key));
            return true;
        }
        if let Some(Reverse(worst)) = self.heap.peek() {
            if key > *worst {
                self.heap.pop();
                self.heap.push(Reverse(key));
            }
        }
        false
    }

    /// The kept pairs, best first.
    fn into_sorted(self) -> Vec<(NodeId, NodeId, f64)> {
        let mut keys: Vec<PairKey> = self.heap.into_iter().map(|Reverse(k)| k).collect();
        keys.sort_by(|a, b| b.cmp(a));
        keys.into_iter()
            .map(|(Score(s), Reverse(a), Reverse(b))| (a, b, s))
            .collect()
    }
}

/// Members of `labels` (ids only), charged to `account`.
async fn label_members(
    snapshot: &Snapshot<'_>,
    labels: &[String],
    account: &mut Account,
) -> Result<HashSet<NodeId>, ExecError> {
    let mut members = HashSet::new();
    for label in labels {
        let views = snapshot
            .scan_label_with_predicates_and_projection(label, &[], Some(&[]))
            .await?;
        account.add(views.len().saturating_mul(SET_BYTES))?;
        members.extend(views.into_iter().map(|view| view.id));
        namidb_storage::cancel::check()?;
    }
    Ok(members)
}

fn edge_types_of(snapshot: &Snapshot<'_>, options: &Options) -> Vec<String> {
    match &options.edge_types {
        Some(types) => types.clone(),
        None => snapshot.observed_edge_types(),
    }
}

/// `CALL algo.nodeSimilarity(...)`.
pub(super) async fn node_similarity_procedure(
    args: &[Expression],
    yield_items: &[(String, String)],
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    let options = parse_options(args, params)?;
    CALLS.fetch_add(1, AtomicOrdering::Relaxed);
    let mut account = Account::new();
    let pairs = match &options.nodes {
        Some(nodes) => pairwise(snapshot, &options, nodes, &mut account).await,
        None => all_pairs(snapshot, &options, &mut account).await,
    };
    let pairs = pairs.inspect_err(|error| {
        if matches!(error, ExecError::MemoryLimit(_)) {
            MEMORY_STOPS.fetch_add(1, AtomicOrdering::Relaxed);
        }
    })?;
    let wants_nodes = yield_items.is_empty()
        || yield_items
            .iter()
            .any(|(column, _)| column == "node1" || column == "node2");
    let hydrated = if wants_nodes && hydrate_enabled() {
        hydrate_pair_nodes(snapshot, &pairs).await?
    } else {
        HashMap::new()
    };
    // Every hydrated copy a row carries is charged: a node of many pairs
    // (and its properties) is cloned into each of them.
    let mut raw = Vec::with_capacity(pairs.len());
    for (a, b, s) in pairs {
        let mut node = |id: NodeId| -> Result<RuntimeValue, ExecError> {
            match hydrated.get(&id) {
                Some((value, bytes)) => {
                    account.add(*bytes)?;
                    Ok(value.clone())
                }
                None => Ok(node_runtime(id)),
            }
        };
        let (a, b) = (node(a)?, node(b)?);
        raw.push(vec![a, b, RuntimeValue::Float(s)]);
    }
    project_proc_rows(PROC, &COLUMNS, raw, yield_items)
}

/// `NAMIDB_NODE_SIMILARITY_HYDRATE=0`: `node1` / `node2` are bare node
/// references (no labels or properties), as in 3.6.0-rc1.
fn hydrate_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("NAMIDB_NODE_SIMILARITY_HYDRATE").as_deref(),
            Ok("0" | "false" | "off")
        )
    })
}

/// Nodes of the result pairs read once each, so `node1.prop` and
/// `RETURN node1` see the stored node like any matched node.
async fn hydrate_pair_nodes(
    snapshot: &Snapshot<'_>,
    pairs: &[(NodeId, NodeId, f64)],
) -> Result<HashMap<NodeId, (RuntimeValue, usize)>, ExecError> {
    const CHUNK: usize = 1024;
    let mut ids: Vec<NodeId> = pairs.iter().flat_map(|(a, b, _)| [*a, *b]).collect();
    ids.sort_unstable();
    ids.dedup();
    let mut out = HashMap::with_capacity(ids.len());
    for chunk in ids.chunks(CHUNK) {
        namidb_storage::cancel::check()?;
        let views = snapshot.batch_lookup_nodes("", chunk).await?;
        for (id, view) in chunk.iter().zip(views) {
            if let Some(view) = view {
                let value = RuntimeValue::Node(Arc::new(crate::exec::NodeValue::from(view)));
                // Per holder, as in 3.7: the procedure's own byte cap
                // (NAMIDB_ALGO_NODE_SIMILARITY_MAX_BYTES) counts each pair's
                // node in full.
                let bytes = crate::exec::memory::estimate_value_bytes_per_holder(&value);
                out.insert(*id, (value, bytes));
            }
        }
    }
    Ok(out)
}

/// The projected adjacency of the all-pairs form: owners (the compared
/// nodes) and neighbours interned to dense ids, one neighbour list per owner.
#[derive(Default)]
struct Interner {
    sources: Option<HashSet<NodeId>>,
    neighbors: Option<HashSet<NodeId>>,
    owner_index: HashMap<NodeId, u32>,
    owner_ids: Vec<NodeId>,
    adjacency: Vec<Vec<u32>>,
    neighbor_index: HashMap<NodeId, u32>,
}

impl Interner {
    /// Record that `owner` reaches `neighbor`, unless a label filter drops
    /// either end.
    fn link(
        &mut self,
        owner: NodeId,
        neighbor: NodeId,
        account: &mut Account,
    ) -> Result<(), ExecError> {
        if self.sources.as_ref().is_some_and(|s| !s.contains(&owner))
            || self
                .neighbors
                .as_ref()
                .is_some_and(|n| !n.contains(&neighbor))
        {
            return Ok(());
        }
        let o = match self.owner_index.get(&owner) {
            Some(&o) => o,
            None => {
                account.add(INTERN_BYTES + LIST_BYTES)?;
                let o = u32::try_from(self.owner_ids.len())
                    .map_err(|_| bad("compares more nodes than it can index"))?;
                self.owner_index.insert(owner, o);
                self.owner_ids.push(owner);
                self.adjacency.push(Vec::new());
                o
            }
        };
        let n = match self.neighbor_index.get(&neighbor) {
            Some(&n) => n,
            None => {
                account.add(INTERN_BYTES)?;
                let n = u32::try_from(self.neighbor_index.len())
                    .map_err(|_| bad("reads more neighbours than it can index"))?;
                self.neighbor_index.insert(neighbor, n);
                n
            }
        };
        let list = &mut self.adjacency[o as usize];
        let before = list.capacity();
        list.push(n);
        account.add(list.capacity().saturating_sub(before).saturating_mul(4))
    }
}

/// The all-pairs form.
async fn all_pairs(
    snapshot: &Snapshot<'_>,
    options: &Options,
    account: &mut Account,
) -> Result<Vec<(NodeId, NodeId, f64)>, ExecError> {
    let sources = match &options.source_labels {
        Some(labels) => Some(label_members(snapshot, labels, account).await?),
        None => None,
    };
    let neighbors = match &options.neighbor_labels {
        Some(labels) => Some(label_members(snapshot, labels, account).await?),
        None => None,
    };

    let mut graph = Interner {
        sources,
        neighbors,
        ..Interner::default()
    };
    let mut probe = crate::exec::limits::DeadlineProbe::new();
    for edge_type in edge_types_of(snapshot, options) {
        let mut cursor = snapshot.edge_scan_cursor(&edge_type).await?;
        loop {
            let batch = cursor.next_batch(EDGE_BATCH).await?;
            if batch.is_empty() {
                break;
            }
            for edge in &batch {
                probe.tick()?;
                match options.direction {
                    AlgoDirection::Natural => graph.link(edge.src, edge.dst, account)?,
                    AlgoDirection::Reverse => graph.link(edge.dst, edge.src, account)?,
                    AlgoDirection::Undirected => {
                        graph.link(edge.src, edge.dst, account)?;
                        if edge.src != edge.dst {
                            graph.link(edge.dst, edge.src, account)?;
                        }
                    }
                }
            }
            namidb_storage::cancel::check()?;
        }
    }
    let Interner {
        owner_ids,
        mut adjacency,
        neighbor_index,
        ..
    } = graph;
    let neighbor_count = neighbor_index.len();
    drop(neighbor_index);

    // Sets, degree filter, inverted index.
    let owners = owner_ids.len();
    let mut kept = vec![false; owners];
    let mut inverted: Vec<Vec<u32>> = vec![Vec::new(); neighbor_count];
    account.add(
        neighbor_count
            .saturating_mul(LIST_BYTES)
            .saturating_add(owners),
    )?;
    for (o, list) in adjacency.iter_mut().enumerate() {
        probe.tick()?;
        list.sort_unstable();
        list.dedup();
        let degree = list.len();
        if degree < options.degree_cutoff.max(1) || degree > options.upper_degree_cutoff {
            continue;
        }
        kept[o] = true;
        for &n in list.iter() {
            let postings = &mut inverted[n as usize];
            let before = postings.capacity();
            postings.push(o as u32);
            account.add(postings.capacity().saturating_sub(before).saturating_mul(4))?;
        }
    }

    // Compare each kept owner with the owners it shares a neighbour with,
    // in node-id order so the output is deterministic.
    let mut order: Vec<u32> = (0..owners as u32).filter(|&o| kept[o as usize]).collect();
    order.sort_unstable_by_key(|&o| owner_ids[o as usize]);
    let mut shared = vec![0u32; owners];
    let mut touched: Vec<u32> = Vec::new();
    // `shared` and `touched` (4 bytes each per owner) plus `order`.
    account.add(owners.saturating_mul(12))?;

    let mut global = (options.top_n > 0).then(|| Best::new(options.top_n));
    let mut out: Vec<(NodeId, NodeId, f64)> = Vec::new();
    let mut kept_rows = 0usize;
    for &a in &order {
        let left = adjacency[a as usize].len();
        for &n in &adjacency[a as usize] {
            for &b in &inverted[n as usize] {
                probe.tick()?;
                if b == a {
                    continue;
                }
                let count = &mut shared[b as usize];
                if *count == 0 {
                    touched.push(b);
                }
                *count += 1;
            }
        }
        let node1 = owner_ids[a as usize];
        let mut best = Best::new(options.top_k);
        for b in touched.drain(..) {
            probe.tick()?;
            let common = std::mem::take(&mut shared[b as usize]) as usize;
            let right = adjacency[b as usize].len();
            let similarity = options.metric.score(common, left, right);
            if similarity < options.cutoff {
                continue;
            }
            best.offer((
                Score(similarity),
                Reverse(owner_ids[b as usize]),
                Reverse(node1),
            ));
        }
        for (node2, _, similarity) in best.into_sorted() {
            match &mut global {
                Some(global) => {
                    if global.offer((Score(similarity), Reverse(node1), Reverse(node2))) {
                        account.add(PAIR_BYTES)?;
                    }
                }
                None => {
                    out.push((node1, node2, similarity));
                    kept_rows += 1;
                    account.add(PAIR_BYTES)?;
                    crate::exec::limits::check_row_cap(kept_rows)?;
                }
            }
        }
    }
    drop(inverted);
    drop(adjacency);
    if let Some(global) = global {
        out = global.into_sorted();
        crate::exec::limits::check_row_cap(out.len())?;
    }
    // The working state is gone; only the rows stay charged.
    let state = account
        .bytes
        .saturating_sub(out.len().saturating_mul(PAIR_BYTES));
    account.release(state);
    Ok(out)
}

/// The pairwise form over a given node list.
async fn pairwise(
    snapshot: &Snapshot<'_>,
    options: &Options,
    nodes: &[NodeId],
    account: &mut Account,
) -> Result<Vec<(NodeId, NodeId, f64)>, ExecError> {
    let edge_types = edge_types_of(snapshot, options);
    let direction = match options.direction {
        AlgoDirection::Natural => RelationshipDirection::Right,
        AlgoDirection::Reverse => RelationshipDirection::Left,
        AlgoDirection::Undirected => RelationshipDirection::Both,
    };
    let mut sets: Vec<Vec<NodeId>> = Vec::with_capacity(nodes.len());
    account.add(nodes.len().saturating_mul(LIST_BYTES))?;
    for &node in nodes {
        namidb_storage::cancel::check()?;
        let edges = if edge_types.is_empty() {
            Vec::new()
        } else {
            neighbours_of_any(
                snapshot,
                &edge_types,
                direction,
                node,
                EdgeReadMode::Topology,
                None,
            )
            .await?
        };
        let mut neighbors: Vec<NodeId> = edges
            .iter()
            .map(|edge| if edge.src == node { edge.dst } else { edge.src })
            .collect();
        drop(edges);
        neighbors.sort_unstable();
        neighbors.dedup();
        if let Some(labels) = &options.neighbor_labels {
            let mut keep = vec![false; neighbors.len()];
            for label in labels {
                let found = snapshot.batch_lookup_nodes(label, &neighbors).await?;
                for (slot, view) in keep.iter_mut().zip(found) {
                    *slot |= view.is_some();
                }
            }
            let mut flags = keep.into_iter();
            neighbors.retain(|_| flags.next().unwrap_or(false));
        }
        account.add(neighbors.len().saturating_mul(16))?;
        sets.push(neighbors);
    }

    let eligible: Vec<usize> = (0..nodes.len())
        .filter(|&i| {
            let degree = sets[i].len();
            degree >= options.degree_cutoff && degree <= options.upper_degree_cutoff
        })
        .collect();
    let mut probe = crate::exec::limits::DeadlineProbe::new();
    let mut global = (options.top_n > 0).then(|| Best::new(options.top_n));
    let mut out = Vec::new();
    for (x, &i) in eligible.iter().enumerate() {
        for &j in &eligible[x + 1..] {
            // One tick per pair too: with `degreeCutoff: 0` empty sets
            // intersect without a step, and a below-cutoff pair emits no
            // row, so the deadline and cancel must not rely on either.
            probe.tick()?;
            let common = sorted_intersection(&sets[i], &sets[j], &mut probe)?;
            let similarity = options.metric.score(common, sets[i].len(), sets[j].len());
            if similarity < options.cutoff {
                continue;
            }
            match &mut global {
                Some(global) => {
                    if global.offer((Score(similarity), Reverse(nodes[i]), Reverse(nodes[j]))) {
                        account.add(PAIR_BYTES)?;
                    }
                }
                None => {
                    out.push((nodes[i], nodes[j], similarity));
                    account.add(PAIR_BYTES)?;
                    crate::exec::limits::check_row_cap(out.len())?;
                }
            }
        }
    }
    if let Some(global) = global {
        out = global.into_sorted();
        crate::exec::limits::check_row_cap(out.len())?;
    }
    Ok(out)
}

/// `|a ∩ b|` of two sorted, deduplicated lists.
fn sorted_intersection(
    a: &[NodeId],
    b: &[NodeId],
    probe: &mut crate::exec::limits::DeadlineProbe,
) -> Result<usize, ExecError> {
    let (mut i, mut j, mut common) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        probe.tick()?;
        match a[i].cmp(&b[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                common += 1;
                i += 1;
                j += 1;
            }
        }
    }
    Ok(common)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_score_shared_neighbours() {
        assert_eq!(Metric::Jaccard.score(2, 3, 3), 0.5);
        assert_eq!(Metric::Overlap.score(2, 2, 5), 1.0);
        assert_eq!(Metric::Jaccard.score(0, 0, 0), 0.0);
    }

    #[test]
    fn best_keeps_highest_then_smallest_ids() {
        let id = |n: u128| NodeId::from_uuid(uuid::Uuid::from_u128(n));
        let mut best = Best::new(2);
        best.offer((Score(0.5), Reverse(id(3)), Reverse(id(1))));
        best.offer((Score(0.9), Reverse(id(4)), Reverse(id(1))));
        best.offer((Score(0.5), Reverse(id(2)), Reverse(id(1))));
        best.offer((Score(0.1), Reverse(id(5)), Reverse(id(1))));
        let kept: Vec<_> = best
            .into_sorted()
            .into_iter()
            .map(|(a, _, s)| (a, s))
            .collect();
        assert_eq!(kept, vec![(id(4), 0.9), (id(2), 0.5)]);
    }
}

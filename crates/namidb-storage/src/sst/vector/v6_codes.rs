//! Resident int8 codes of VG6 delta segments.
//!
//! A VG6 delta is exact f32, and [`VectorV6Reader::search_exact`] reads,
//! decompresses and scores every page of it on every query. Under sustained
//! writes an index carries tens of thousands of such rows, so each query paid
//! O(delta bytes) of decompression and f64 arithmetic.
//!
//! [`VectorV6Reader::search_coded`] keeps, per segment and process, an int8
//! code of every live row together with the norm of its quantisation residual
//! (built by the first query's exact scan, bounded by a process-wide byte
//! budget that never evicts live entries, and keyed by the immutable segment
//! id). A query bounds every eligible row's
//! exact score from the codes (see [`crate::vector_tail`]), and reads and
//! scores in f32 only the pages holding rows whose upper bound reaches the
//! `k`-th best lower bound. The hits are the same rows, with the same exact
//! scores and tie order, as the full exact scan.
//!
//! A page holds 256 rows, so the few hundred rows whose bound still reaches
//! the top-`k` of a fresh delta fall on nearly every page: re-scoring them
//! from pages decompressed and decoded about the whole segment per query.
//! A segment small enough for a second budget
//! (`NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES`) also keeps its decoded f32 rows
//! resident next to the codes, and its candidates are re-scored from them
//! with the same exact score and in the same order, reading no page.

use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use uuid::Uuid;

use super::{
    compare_hits, decode_block, decode_vector_page, metric_score, validate_query, RankedHit,
    VectorPageRow, VectorV6Hit, VectorV6Reader, VectorV6SearchResult,
};
use crate::error::Result;
use crate::manifest::VectorMetric;
use crate::sst::search_delta::SearchFilterValue;
use crate::vector_tail::{encode_code, retain_possible_top_k, PreparedQuery, TailCode};

/// One live row of a segment.
#[derive(Debug)]
struct CodedRow {
    ordinal: u64,
    /// Index of the page holding the row.
    page: u32,
    /// `None` when the code cannot bound the score; always rescored.
    code: Option<TailCode>,
}

#[derive(Debug)]
struct SegmentCodes {
    metric: VectorMetric,
    dim: u32,
    rows: Vec<CodedRow>,
    bytes: usize,
    /// The decoded rows, in `rows` order, when the exact-row budget admitted
    /// them; [`Self::exact_bytes`] is their resident size.
    exact: Option<ExactRows>,
    exact_bytes: usize,
}

/// Every row of a segment as its pages decode it, index-aligned with
/// [`SegmentCodes::rows`]: what a page read would hand the exact scorer.
#[derive(Debug, Default)]
struct ExactRows {
    node_ids: Vec<[u8; 16]>,
    lsns: Vec<u64>,
    payload_fingerprints: Vec<u64>,
    /// `rows * dim` values, row after row.
    vectors: Vec<f32>,
}

impl ExactRows {
    fn push(&mut self, row: &VectorPageRow) {
        self.node_ids.push(row.node_id);
        self.lsns.push(row.lsn);
        self.payload_fingerprints.push(row.payload_fingerprint);
        self.vectors.extend_from_slice(&row.vector);
    }
}

/// Default process-wide budget for resident VG6 codes: about a quarter of the
/// f32 bytes it replaces at 1024 dimensions, so 64 MiB keeps ~55k delta rows
/// resident. Shared-cache reclamation under memory pressure empties it.
const DEFAULT_CODE_CACHE_BYTES: usize = 64 * 1024 * 1024;

fn code_cache_bytes() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_CODE_CACHE_BYTES")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(DEFAULT_CODE_CACHE_BYTES)
    })
}

/// Default process-wide budget for the decoded f32 rows kept next to the
/// codes: a 3.7-sized unclustered tail (32Ki rows) at 1024 dimensions,
/// about 43k rows at 768. A tail that outgrows this (or the code budget) is
/// re-scored from pages on every query, which at 768 dimensions and a
/// 128Ki-row tail measured 0.75 s p50 against 54 ms with every row resident.
/// So the flat tail's default cap is derived from what these two budgets
/// hold at the index's dimension ([`resident_tail_rows`], used by
/// `search_lsm_compact`), not the other way round: the defaults stay at
/// their 3.7 size and no plan's memory grows. Shared-cache reclamation
/// under memory pressure empties it with the codes; `0` keeps no rows (the
/// 3.7 page re-score).
const DEFAULT_EXACT_ROW_CACHE_BYTES: usize = 128 * 1024 * 1024;

fn exact_row_cache_bytes() -> usize {
    #[cfg(test)]
    if let Some(bytes) = EXACT_ROW_BUDGET_FOR_TESTS.with(std::cell::Cell::get) {
        return bytes;
    }
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(DEFAULT_EXACT_ROW_CACHE_BYTES)
    })
}

#[cfg(test)]
thread_local! {
    pub(crate) static EXACT_ROW_BUDGET_FOR_TESTS: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Flat-tail rows of `dim` dimensions whose codes and decoded rows both fit
/// the process-wide budgets ([`code_cache_bytes`] and
/// [`exact_row_cache_bytes`], each with its operator setting). A tail this
/// size or smaller is searched from resident memory; past it, the rows that
/// do not fit are re-scored from pages on every query.
pub(crate) fn resident_tail_rows(dim: u32) -> u64 {
    resident_tail_rows_within(dim, code_cache_bytes(), exact_row_cache_bytes())
}

/// [`resident_tail_rows`] for given code and decoded-row budgets.
pub(crate) fn resident_tail_rows_within(dim: u32, code_budget: usize, row_budget: usize) -> u64 {
    let dim = dim.max(1) as usize;
    let codes = code_budget / coded_row_bytes(dim);
    let rows = row_budget / exact_row_bytes(dim);
    u64::try_from(codes.min(rows)).unwrap_or(u64::MAX)
}

/// Resident bytes of one row's decoded copy at `dim` dimensions.
fn exact_row_bytes(dim: usize) -> usize {
    16 + 8 + 8 + dim.saturating_mul(std::mem::size_of::<f32>())
}

/// Codes not used for this long are dropped first: a delta merged away by
/// compaction is never asked for again.
const CODE_IDLE: Duration = Duration::from_secs(120);

#[derive(Default)]
struct CodeCache {
    entries: HashMap<Uuid, (Arc<SegmentCodes>, Instant)>,
    bytes: usize,
    /// Of the entries' [`SegmentCodes::exact_bytes`].
    exact_bytes: usize,
    /// Segments [`forget_resident_codes`] dropped, and when. A query still
    /// reading one from an older snapshot would otherwise install it again
    /// and hold the room of the live tail for another [`CODE_IDLE`]; for
    /// that long it is answered by the exact scan instead.
    retired: HashMap<Uuid, Instant>,
}

impl CodeCache {
    fn get(&mut self, id: &Uuid) -> Option<Arc<SegmentCodes>> {
        self.entries.get_mut(id).map(|(codes, used)| {
            *used = Instant::now();
            Arc::clone(codes)
        })
    }

    /// Whether `bytes` more fit once idle entries are dropped. Live entries
    /// are never evicted to make room: deltas are read in turn by every
    /// query, so evicting one to admit another only moves the miss (every
    /// query would rebuild codes and none would use them).
    fn admits(&mut self, bytes: usize, budget: usize) -> bool {
        if self.bytes.saturating_add(bytes) > budget {
            self.evict_idle();
        }
        self.bytes.saturating_add(bytes) <= budget
    }

    fn evict_idle(&mut self) {
        let now = Instant::now();
        let idle: Vec<Uuid> = self
            .entries
            .iter()
            .filter(|(_, (_, used))| now.duration_since(*used) >= CODE_IDLE)
            .map(|(id, _)| *id)
            .collect();
        for id in idle {
            if let Some((evicted, _)) = self.entries.remove(&id) {
                self.bytes -= evicted.bytes;
                self.exact_bytes -= evicted.exact_bytes;
            }
        }
    }

    /// Whether `bytes` more decoded rows fit `budget`, on the same terms as
    /// [`Self::admits`]: idle entries go first, live ones are never evicted.
    fn admits_exact(&mut self, bytes: usize, budget: usize) -> bool {
        if budget == 0 {
            return false;
        }
        if self.exact_bytes.saturating_add(bytes) > budget {
            self.evict_idle();
        }
        self.exact_bytes.saturating_add(bytes) <= budget
    }

    /// Install `codes`; its decoded rows only when they fit `exact_budget`
    /// too (the codes alone are kept otherwise).
    fn insert(&mut self, id: Uuid, mut codes: SegmentCodes, budget: usize, exact_budget: usize) {
        if let Some((old, _)) = self.entries.remove(&id) {
            self.bytes -= old.bytes;
            self.exact_bytes -= old.exact_bytes;
        }
        if self.is_retired(&id) || !self.admits(codes.bytes, budget) {
            return;
        }
        if codes.exact.is_some() && !self.admits_exact(codes.exact_bytes, exact_budget) {
            codes.exact = None;
            codes.exact_bytes = 0;
        }
        self.bytes += codes.bytes;
        self.exact_bytes += codes.exact_bytes;
        self.entries.insert(id, (Arc::new(codes), Instant::now()));
    }

    /// Whether `id` was forgotten less than [`CODE_IDLE`] ago.
    fn is_retired(&self, id: &Uuid) -> bool {
        self.retired
            .get(id)
            .is_some_and(|at| at.elapsed() < CODE_IDLE)
    }

    /// Drop the entries of `segments` and keep them out for [`CODE_IDLE`].
    fn forget(&mut self, segments: impl IntoIterator<Item = Uuid>) {
        let now = Instant::now();
        self.retired
            .retain(|_, at| now.duration_since(*at) < CODE_IDLE);
        for id in segments {
            if let Some((forgotten, _)) = self.entries.remove(&id) {
                self.bytes -= forgotten.bytes;
                self.exact_bytes -= forgotten.exact_bytes;
            }
            self.retired.insert(id, now);
        }
    }
}

fn cache() -> &'static Mutex<CodeCache> {
    static CACHE: OnceLock<Mutex<CodeCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(CodeCache::default()))
}

/// `(budget, resident)` bytes of the resident-code cache, for the per-tier
/// cache metrics ([`crate::cache_tiers`]).
pub fn resident_code_cache_bytes() -> (usize, usize) {
    let resident = cache().lock().map(|cache| cache.bytes).unwrap_or(0);
    (code_cache_bytes(), resident)
}

/// `(budget, resident)` bytes of the decoded delta rows kept next to the
/// codes (`NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES`), for the per-tier cache
/// metrics ([`crate::cache_tiers`]). The codes' own bytes are in
/// [`resident_code_cache_bytes`].
pub fn resident_exact_row_cache_bytes() -> (usize, usize) {
    let resident = cache().lock().map(|cache| cache.exact_bytes).unwrap_or(0);
    (exact_row_cache_bytes(), resident)
}

/// Drop the resident codes (and decoded rows) of `segments`, which a
/// compaction just merged away. Every live delta is read by every query, so
/// an entry is otherwise only dropped once idle for [`CODE_IDLE`]; until
/// then merged-away entries hold budget a new merge output needs, and that
/// output is re-scored from pages on every query (measured under sustained
/// writes: plateaus of about 110 ms at a 20k-row 768-dim tail, on 3.7.0
/// too). A query still reading such a segment from an older snapshot gets
/// the same hits by the exact scan, and does not install it again for
/// [`CODE_IDLE`].
pub(crate) fn forget_resident_codes(segments: impl IntoIterator<Item = Uuid>) {
    if let Ok(mut cache) = cache().lock() {
        cache.forget(segments);
    }
}

/// Drop every resident code; the next query per segment rebuilds them.
pub(crate) fn clear_resident_codes() {
    if let Ok(mut cache) = cache().lock() {
        cache.entries.clear();
        cache.bytes = 0;
        cache.exact_bytes = 0;
    }
}

/// Resident bytes of one row's code at `dim` dimensions.
fn coded_row_bytes(dim: usize) -> usize {
    std::mem::size_of::<CodedRow>() + std::mem::size_of::<TailCode>() + dim
}

impl VectorV6Reader {
    fn cached_codes(&self) -> Option<Arc<SegmentCodes>> {
        let id = self.footer.binding.segment.sst_id;
        cache()
            .lock()
            .ok()
            .and_then(|mut cache| cache.get(&id))
            .filter(|codes| codes.metric == self.footer.metric && codes.dim == self.footer.dim)
    }

    /// Whether this segment's codes would be admitted now.
    fn codes_admitted(&self) -> bool {
        let budget = code_cache_bytes();
        let estimate = usize::try_from(self.footer.binding.segment.live_payload_count)
            .unwrap_or(usize::MAX)
            .saturating_mul(coded_row_bytes(self.footer.dim as usize));
        let id = self.footer.binding.segment.sst_id;
        budget > 0
            && cache()
                .lock()
                .is_ok_and(|mut cache| !cache.is_retired(&id) && cache.admits(estimate, budget))
    }

    /// [`Self::search_exact`] served from resident codes: the same hits with
    /// the same exact scores, reading only the pages that can hold them.
    ///
    /// Without resident codes, a segment the cache admits is answered by one
    /// exact pass that also encodes every row (so the first query costs what
    /// the exact scan costs and later ones read only candidate pages). `None`
    /// when the cache cannot admit it; the caller then runs the exact scan.
    pub(crate) async fn search_coded(
        &self,
        query: &[f32],
        k: usize,
        groups: &[(String, Vec<SearchFilterValue>)],
    ) -> Result<Option<VectorV6SearchResult>> {
        validate_query(query, self.footer.dim)?;
        if k == 0 || self.footer.binding.segment.live_payload_count == 0 {
            return Ok(None);
        }
        let codes = match self.cached_codes() {
            Some(codes) => codes,
            None if self.codes_admitted() => {
                return self
                    .search_exact_and_encode(query, k, groups)
                    .await
                    .map(Some)
            }
            None => return Ok(None),
        };
        let (allowed, applied_filter_groups) = self.load_filter_mask(groups).await?;
        let prepared = PreparedQuery::new(query, self.footer.metric);
        let mut always: Vec<usize> = Vec::new();
        let mut bounded: Vec<(f64, f64, usize)> = Vec::new();
        let mut eligible_rows_seen = 0_usize;
        for (index, row) in codes.rows.iter().enumerate() {
            if allowed
                .as_ref()
                .is_some_and(|mask| !mask.contains(row.ordinal))
            {
                continue;
            }
            eligible_rows_seen += 1;
            match row.code.as_ref().and_then(|code| prepared.bounds(code)) {
                Some((lower, upper)) => bounded.push((lower, upper, index)),
                None => always.push(index),
            }
        }
        retain_possible_top_k(&mut bounded, k);
        always.extend(bounded.into_iter().map(|(_, _, index)| index));
        let higher_is_better = self.footer.metric != VectorMetric::Euclidean;

        if let Some(exact) = codes.exact.as_ref() {
            // The decoded rows are resident: re-score the candidates from
            // them in row order, which is the page path's order (pages
            // ascending, rows within a page ascending), with the same score.
            always.sort_unstable();
            let dim = self.footer.dim as usize;
            let mut heap = BinaryHeap::with_capacity(k.saturating_add(1));
            for index in always {
                crate::cancel::check()?;
                let vector = exact
                    .vectors
                    .get(index * dim..(index + 1) * dim)
                    .ok_or_else(|| {
                        crate::error::Error::invariant("vector v6 resident row out of range")
                    })?;
                push_hit(
                    &mut heap,
                    k,
                    higher_is_better,
                    VectorV6Hit {
                        node_id: exact.node_ids[index],
                        lsn: exact.lsns[index],
                        payload_fingerprint: exact.payload_fingerprints[index],
                        score: metric_score(self.footer.metric, vector, query),
                    },
                );
            }
            record_exact_rows_served();
            return Ok(Some(finish_ranked(
                heap,
                higher_is_better,
                applied_filter_groups,
                self.footer.pages.len(),
                eligible_rows_seen,
                0,
            )));
        }

        // Rescore the candidates exactly, one read per page that holds any.
        let mut by_page: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
        for index in always {
            let row = &codes.rows[index];
            by_page.entry(row.page).or_default().push(row.ordinal);
        }
        let pages: Vec<u32> = by_page.keys().copied().collect();
        let ranges = pages
            .iter()
            .map(|page| self.footer.pages[*page as usize].wire.range())
            .collect::<Result<Vec<_>>>()?;
        let wires = self.source.read_ranges(&ranges).await?;
        let mut heap = BinaryHeap::with_capacity(k.saturating_add(1));
        let mut peak_live_bytes = 0_usize;
        for (page, compressed) in pages.iter().zip(wires) {
            crate::cancel::check()?;
            let reference = &self.footer.pages[*page as usize];
            let raw = decode_block(&compressed, &reference.wire, "vector page")?;
            peak_live_bytes = peak_live_bytes.max(raw.len());
            let wanted = &by_page[page];
            for row in decode_vector_page(&raw, reference, self.footer.dim)? {
                if !wanted.contains(&row.ordinal) {
                    continue;
                }
                push_ranked(
                    &mut heap,
                    k,
                    higher_is_better,
                    self.footer.metric,
                    &row,
                    query,
                );
            }
        }
        Ok(Some(finish_ranked(
            heap,
            higher_is_better,
            applied_filter_groups,
            self.footer.pages.len(),
            eligible_rows_seen,
            peak_live_bytes,
        )))
    }

    /// The exact scan of [`Self::search_exact`], encoding every row on the
    /// way and installing the codes.
    async fn search_exact_and_encode(
        &self,
        query: &[f32],
        k: usize,
        groups: &[(String, Vec<SearchFilterValue>)],
    ) -> Result<VectorV6SearchResult> {
        let (allowed, applied_filter_groups) = self.load_filter_mask(groups).await?;
        let higher_is_better = self.footer.metric != VectorMetric::Euclidean;
        let mut heap = BinaryHeap::with_capacity(k.saturating_add(1));
        let mut eligible_rows_seen = 0_usize;
        let mut peak_live_bytes = 0_usize;
        let mut rows = Vec::new();
        let mut bytes = 0_usize;
        // The decoded rows are kept too when the exact-row budget can hold
        // the whole segment (checked before copying any of them).
        let exact_estimate = usize::try_from(self.footer.binding.segment.live_payload_count)
            .unwrap_or(usize::MAX)
            .saturating_mul(exact_row_bytes(self.footer.dim as usize));
        let exact_budget = exact_row_cache_bytes();
        let mut exact = (exact_budget > 0
            && cache()
                .lock()
                .is_ok_and(|mut cache| cache.admits_exact(exact_estimate, exact_budget)))
        .then(ExactRows::default);
        for (page_index, page) in self.footer.pages.iter().enumerate() {
            crate::cancel::check()?;
            let compressed = self.source.read_range(page.wire.range()?).await?;
            let raw = decode_block(&compressed, &page.wire, "vector page")?;
            drop(compressed);
            peak_live_bytes = peak_live_bytes.max(raw.len());
            for row in decode_vector_page(&raw, page, self.footer.dim)? {
                let code = encode_code(&row.vector, self.footer.metric);
                bytes += std::mem::size_of::<CodedRow>() + code.as_ref().map_or(0, TailCode::bytes);
                rows.push(CodedRow {
                    ordinal: row.ordinal,
                    page: page_index as u32,
                    code,
                });
                if let Some(exact) = exact.as_mut() {
                    exact.push(&row);
                }
                if allowed
                    .as_ref()
                    .is_some_and(|mask| !mask.contains(row.ordinal))
                {
                    continue;
                }
                eligible_rows_seen += 1;
                push_ranked(
                    &mut heap,
                    k,
                    higher_is_better,
                    self.footer.metric,
                    &row,
                    query,
                );
            }
        }
        let exact_bytes = exact.as_ref().map_or(0, |exact| {
            exact.node_ids.len() * (16 + 8 + 8) + exact.vectors.len() * std::mem::size_of::<f32>()
        });
        let codes = SegmentCodes {
            metric: self.footer.metric,
            dim: self.footer.dim,
            rows,
            bytes,
            exact,
            exact_bytes,
        };
        if let Ok(mut cache) = cache().lock() {
            cache.insert(
                self.footer.binding.segment.sst_id,
                codes,
                code_cache_bytes(),
                exact_budget,
            );
        }
        Ok(finish_ranked(
            heap,
            higher_is_better,
            applied_filter_groups,
            self.footer.pages.len(),
            eligible_rows_seen,
            peak_live_bytes,
        ))
    }
}

fn push_ranked(
    heap: &mut BinaryHeap<RankedHit>,
    k: usize,
    higher_is_better: bool,
    metric: VectorMetric,
    row: &VectorPageRow,
    query: &[f32],
) {
    push_hit(
        heap,
        k,
        higher_is_better,
        VectorV6Hit {
            node_id: row.node_id,
            lsn: row.lsn,
            payload_fingerprint: row.payload_fingerprint,
            score: metric_score(metric, &row.vector, query),
        },
    );
}

fn push_hit(heap: &mut BinaryHeap<RankedHit>, k: usize, higher_is_better: bool, hit: VectorV6Hit) {
    heap.push(RankedHit {
        hit,
        higher_is_better,
    });
    if heap.len() > k {
        heap.pop();
    }
}

/// Coded searches answered from resident decoded rows (no page read).
static EXACT_ROWS_SERVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn record_exact_rows_served() {
    EXACT_ROWS_SERVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Coded VG6 searches answered from resident decoded rows since start.
#[cfg(test)]
pub(crate) fn exact_rows_served() -> u64 {
    EXACT_ROWS_SERVED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Install empty codes of `bytes` for segment `id` in the process cache.
#[cfg(test)]
pub(crate) fn install_resident_codes_for_tests(id: Uuid, bytes: usize, exact_bytes: usize) {
    let codes = SegmentCodes {
        metric: VectorMetric::Cosine,
        dim: 4,
        rows: Vec::new(),
        bytes,
        exact: Some(ExactRows::default()),
        exact_bytes,
    };
    cache()
        .lock()
        .unwrap()
        .insert(id, codes, usize::MAX, usize::MAX);
}

/// Whether segment `id` has resident codes in the process cache.
#[cfg(test)]
pub(crate) fn has_resident_codes(id: Uuid) -> bool {
    cache().lock().unwrap().entries.contains_key(&id)
}

/// Bytes of decoded VG6 rows held resident next to their codes.
#[cfg(test)]
pub(crate) fn resident_exact_row_bytes() -> usize {
    cache().lock().map_or(0, |cache| cache.exact_bytes)
}

fn finish_ranked(
    heap: BinaryHeap<RankedHit>,
    higher_is_better: bool,
    applied_filter_groups: usize,
    scanned_pages: usize,
    eligible_rows_seen: usize,
    peak_live_bytes: usize,
) -> VectorV6SearchResult {
    let mut ranked = heap
        .into_iter()
        .map(|candidate| candidate.hit)
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| compare_hits(left, right, higher_is_better));
    VectorV6SearchResult {
        hits: ranked,
        applied_filter_groups,
        // Every page was read or accounted for through its codes.
        scanned_pages,
        eligible_rows_seen,
        peak_live_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(bytes: usize) -> SegmentCodes {
        SegmentCodes {
            metric: VectorMetric::Cosine,
            dim: 4,
            rows: Vec::new(),
            bytes,
            exact: None,
            exact_bytes: 0,
        }
    }

    fn codes_with_rows(bytes: usize, exact_bytes: usize) -> SegmentCodes {
        SegmentCodes {
            exact: Some(ExactRows::default()),
            exact_bytes,
            ..codes(bytes)
        }
    }

    #[test]
    fn decoded_rows_stay_only_within_their_own_budget() {
        let mut cache = CodeCache::default();
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        cache.insert(a, codes_with_rows(10, 60), 100, 100);
        // B's codes fit, its rows do not next to a live A: codes only.
        cache.insert(b, codes_with_rows(10, 60), 100, 100);
        assert!(cache.get(&a).unwrap().exact.is_some());
        let b_codes = cache.get(&b).unwrap();
        assert!(b_codes.exact.is_none());
        assert_eq!(b_codes.exact_bytes, 0);
        assert_eq!((cache.bytes, cache.exact_bytes), (20, 60));
        // A zero budget keeps no rows at all.
        let c = Uuid::new_v4();
        cache.insert(c, codes_with_rows(10, 1), 100, 0);
        assert!(cache.get(&c).unwrap().exact.is_none());
        // Idle entries release both budgets.
        cache.entries.get_mut(&a).unwrap().1 = Instant::now() - CODE_IDLE;
        cache.evict_idle();
        assert_eq!((cache.bytes, cache.exact_bytes), (20, 0));
    }

    /// What the default budgets hold, which the default flat-tail cap is
    /// derived from (rW45-2): the decoded rows bind at every dimension.
    #[test]
    fn resident_tail_rows_follow_the_dimension_and_both_budgets() {
        let (codes, rows) = (DEFAULT_CODE_CACHE_BYTES, DEFAULT_EXACT_ROW_CACHE_BYTES);
        // 128 MiB of decoded rows at 32 + 4 * dim bytes each.
        assert_eq!(resident_tail_rows_within(1024, codes, rows), 32_513);
        assert_eq!(resident_tail_rows_within(768, codes, rows), 43_240);
        assert_eq!(resident_tail_rows_within(384, codes, rows), 85_598);
        assert_eq!(resident_tail_rows_within(128, codes, rows), 246_723);
        // The codes bind once the row budget is raised far enough.
        let code_rows = (codes / coded_row_bytes(768)) as u64;
        assert_eq!(resident_tail_rows_within(768, codes, 1 << 40), code_rows);
        // Both scale with their budgets; a zero row budget holds no tail.
        assert_eq!(
            resident_tail_rows_within(768, 4 * codes, 4 * rows),
            4 * 43_240
        );
        assert_eq!(resident_tail_rows_within(768, codes, 0), 0);
        assert_eq!(resident_tail_rows_within(768, 0, rows), 0);
        // A zero dimension is counted as one, never a division by zero.
        assert!(resident_tail_rows_within(0, codes, rows) > 0);
    }

    /// rW45-2: a segment merged away stays out of the caches while older
    /// snapshots may still read it, then may come back.
    #[test]
    fn forgotten_codes_are_not_installed_again_by_an_older_snapshot() {
        let mut cache = CodeCache::default();
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        cache.insert(a, codes_with_rows(60, 60), 100, 100);
        cache.forget([a]);
        assert!(cache.get(&a).is_none());
        assert_eq!((cache.bytes, cache.exact_bytes), (0, 0));
        // A query on the snapshot that still lists A does not bring it back.
        cache.insert(a, codes_with_rows(60, 60), 100, 100);
        assert!(cache.get(&a).is_none());
        assert_eq!((cache.bytes, cache.exact_bytes), (0, 0));
        // The live tail gets the room.
        cache.insert(b, codes_with_rows(60, 60), 100, 100);
        assert!(cache.get(&b).unwrap().exact.is_some());
        // The mark lapses after the idle window and is pruned on the next
        // forget.
        cache.retired.insert(a, Instant::now() - CODE_IDLE);
        assert!(!cache.is_retired(&a));
        cache.forget([]);
        assert!(cache.retired.is_empty());
    }

    #[test]
    fn live_codes_are_never_evicted_to_admit_others() {
        let mut cache = CodeCache::default();
        let (a, b, c) = (Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4());
        cache.insert(a, codes(60), 100, 0);
        // B does not fit next to a live A: it is refused, A stays.
        cache.insert(b, codes(60), 100, 0);
        assert!(cache.get(&a).is_some());
        assert!(cache.get(&b).is_none());
        cache.insert(c, codes(40), 100, 0);
        assert!(cache.get(&c).is_some());
        assert_eq!(cache.bytes, 100);

        // Once A goes idle it makes room.
        cache.entries.get_mut(&a).unwrap().1 = Instant::now() - CODE_IDLE;
        cache.insert(b, codes(60), 100, 0);
        assert!(cache.get(&a).is_none());
        assert!(cache.get(&b).is_some());
        assert_eq!(cache.bytes, 100);
    }
}

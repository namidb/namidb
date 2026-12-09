//! Slimmer manifest bodies with no format change (3.7, S7).
//!
//! Every commit writes a whole manifest body, so whatever a body carries
//! that no reader needs is paid once per commit, for as long as the restore
//! point window keeps the bodies. Two fields grew without bound or carried
//! more than any reader uses:
//!
//! - **Proven-empty event ranges.** Every flush allocates one search event
//!   per index; a flush that changes nothing an index covers proves its event
//!   empty and appended one range for it. An index whose flushes are mostly
//!   empty (a label written often, an index on rarely changed properties)
//!   collected one range per flush, never merged while it had no delta
//!   segment. The ranges are a set of events: adjacent ranges say exactly
//!   what their union says. [`merge_adjacent_ranges`] merges them whenever a
//!   search state changes (a flush, a flush rebase, a compaction), and the
//!   barrier that binds the state is rewritten in the same commit, as for
//!   every other state change. The checks that compared range lists as
//!   append-only prefixes now compare the event sets
//!   ([`same_events_below`], [`events_from`]).
//! - **String statistics.** The per-label `min`/`max` of a Utf8/LargeUtf8
//!   or Binary property held whole values. No planner reads them (string
//!   bounds do not map to a numeric range), and a body repeated them for
//!   every Nodes SST. [`cap_stat_min`] and [`cap_stat_max`] keep a 64-byte
//!   prefix that is still a valid bound, so anything that ever compares
//!   against them stays correct.
//!
//! Both are plain values of the existing fields, so a 3.6.0 engine (and
//! 3.5.5 for a storage-format-2 database) reads, validates and extends
//! bodies written by this build: merged ranges pass the same ordering,
//! partition and containment checks, and an older writer that takes over
//! appends to the merged list, which its own prefix checks accept.
//!
//! Kill switches (read on every use, so a restart is not needed for tests):
//! `NAMIDB_MANIFEST_MERGE_EMPTY_RANGES=0` writes ranges exactly as 3.6 did;
//! `NAMIDB_MANIFEST_STAT_STRING_CAP=0` keeps whole string values. Reading is
//! the same either way.

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use crate::search_lsm::SearchEventRange;
use crate::sst::stats::StatScalar;

/// Kill switch for range merging (default on).
pub const MERGE_EMPTY_RANGES_ENV: &str = "NAMIDB_MANIFEST_MERGE_EMPTY_RANGES";
/// Byte cap on string and binary statistics; `0` keeps whole values.
pub const STAT_STRING_CAP_ENV: &str = "NAMIDB_MANIFEST_STAT_STRING_CAP";
/// Default byte cap on string and binary statistics.
pub const DEFAULT_STAT_STRING_CAP: usize = 64;

/// 0 = follow the environment, 1 = on, 2 = off.
static MERGE_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// `usize::MAX` = follow the environment.
static CAP_OVERRIDE: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Whether a changed search state merges its adjacent proven-empty ranges.
pub fn merge_empty_ranges_enabled() -> bool {
    match MERGE_OVERRIDE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => crate::search_query_telemetry::env_flag(MERGE_EMPTY_RANGES_ENV, true),
    }
}

/// Byte cap on string and binary statistics, `None` when off.
pub fn stat_string_cap() -> Option<usize> {
    let cap = match CAP_OVERRIDE.load(Ordering::Relaxed) {
        usize::MAX => match std::env::var(STAT_STRING_CAP_ENV) {
            Ok(raw) => match raw.trim().parse::<usize>() {
                Ok(cap) => cap,
                Err(_) => {
                    tracing::warn!(
                        value = %raw,
                        "invalid {STAT_STRING_CAP_ENV}; using {DEFAULT_STAT_STRING_CAP}"
                    );
                    DEFAULT_STAT_STRING_CAP
                }
            },
            Err(_) => DEFAULT_STAT_STRING_CAP,
        },
        cap => cap,
    };
    effective_cap(cap)
}

/// A cut shorter than one character could not hold a prefix plus the
/// terminator: a cap below 8 bytes is raised to 8; `0` turns the cap off.
fn effective_cap(cap: usize) -> Option<usize> {
    (cap > 0).then(|| cap.max(8))
}

/// Process-wide override of [`merge_empty_ranges_enabled`] (tests and
/// embedders); `None` follows the environment again.
#[doc(hidden)]
pub fn set_merge_empty_ranges_override(value: Option<bool>) {
    MERGE_OVERRIDE.store(
        match value {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Process-wide override of [`stat_string_cap`] (`Some(0)` turns the cap
/// off); `None` follows the environment again.
#[doc(hidden)]
pub fn set_stat_string_cap_override(value: Option<usize>) {
    CAP_OVERRIDE.store(value.unwrap_or(usize::MAX), Ordering::Relaxed);
}

/// Merge each range into its predecessor when it starts exactly where the
/// predecessor ends. Nothing else changes: a list that is out of order or
/// overlaps is left for validation to reject, never repaired here, so a
/// corrupt list cannot be laundered into a valid one. Returns whether the
/// list changed.
pub fn merge_adjacent_ranges(ranges: &mut Vec<SearchEventRange>) -> bool {
    if ranges.len() < 2
        || ranges.iter().any(|range| !range.is_valid())
        || ranges.windows(2).any(|pair| pair[1].start < pair[0].end)
    {
        return false;
    }
    let before = ranges.len();
    let mut merged: Vec<SearchEventRange> = Vec::with_capacity(ranges.len());
    for range in ranges.drain(..) {
        match merged.last_mut() {
            Some(last) if last.end == range.start => last.end = range.end,
            _ => merged.push(range),
        }
    }
    *ranges = merged;
    ranges.len() != before
}

/// [`merge_adjacent_ranges`] when the switch is on.
pub fn merge_if_enabled(ranges: &mut Vec<SearchEventRange>) {
    if merge_empty_ranges_enabled() {
        merge_adjacent_ranges(ranges);
    }
}

/// The event set of `ranges` as sorted, disjoint, maximal ranges (adjacent
/// and overlapping ranges joined). Used to compare two lists as sets of
/// events, whatever their layout.
pub fn event_set(ranges: &[SearchEventRange]) -> Vec<SearchEventRange> {
    let mut sorted = ranges.to_vec();
    sorted.sort_by_key(|range| (range.start, range.end));
    let mut out: Vec<SearchEventRange> = Vec::with_capacity(sorted.len());
    for range in sorted {
        match out.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => out.push(range),
        }
    }
    out
}

/// The events of `ranges` at or above `at`, in the list's own layout (a
/// range that straddles `at` is cut there). On an append-only list this is
/// exactly the suffix appended after the frontier `at`.
pub fn events_from(ranges: &[SearchEventRange], at: u64) -> Vec<SearchEventRange> {
    ranges
        .iter()
        .filter(|range| range.end > at)
        .map(|range| SearchEventRange::new(range.start.max(at), range.end))
        .collect()
}

/// The events of `ranges` below `at`, as an event set.
pub fn event_set_below(ranges: &[SearchEventRange], at: u64) -> Vec<SearchEventRange> {
    event_set(
        &ranges
            .iter()
            .filter(|range| range.start < at)
            .map(|range| SearchEventRange::new(range.start, range.end.min(at)))
            .collect::<Vec<_>>(),
    )
}

/// The coverage-superset check that replaces the append-only prefix check:
/// `current` proves empty exactly the events `captured` proved below the
/// captured frontier, and anything else it proves lies at or above it (new
/// events only). Merging, which joins ranges without changing the events,
/// passes; a lost or added event below the frontier does not.
pub fn same_events_below(
    captured: &[SearchEventRange],
    current: &[SearchEventRange],
    captured_frontier: u64,
) -> bool {
    event_set_below(current, captured_frontier) == event_set(captured)
        && captured.iter().all(|range| range.end <= captured_frontier)
}

/// Cut a Utf8 value to at most `cap` bytes on a character boundary.
fn utf8_prefix(value: &str, cap: usize) -> &str {
    let mut end = cap.min(value.len());
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

/// A lower bound for every value of a column whose minimum is `value`: the
/// value itself when it fits, otherwise its prefix of at most `cap` bytes
/// (cut on a character boundary for text). A prefix is never greater than
/// the value it prefixes.
pub fn cap_stat_min(value: StatScalar, cap: Option<usize>) -> StatScalar {
    let Some(cap) = cap else {
        return value;
    };
    match value {
        StatScalar::Utf8(s) if s.len() > cap => StatScalar::Utf8(utf8_prefix(&s, cap).to_string()),
        StatScalar::LargeUtf8(s) if s.len() > cap => {
            StatScalar::LargeUtf8(utf8_prefix(&s, cap).to_string())
        }
        StatScalar::Binary(b) if b.len() > cap => StatScalar::Binary(b[..cap].to_vec()),
        other => other,
    }
}

/// An upper bound for every value of a column whose maximum is `value`.
///
/// Text: the prefix (at most `cap - 4` bytes, cut on a character boundary)
/// followed by U+10FFFF, the greatest scalar value. Any string sharing the
/// prefix continues with a character no greater than U+10FFFF, and UTF-8
/// byte order is code point order, so the bound is strictly greater unless
/// the next character is U+10FFFF itself; then the whole value is kept.
///
/// Binary: the prefix with its last byte below 0xFF incremented and the rest
/// dropped, which is greater than every value sharing the prefix; a prefix of
/// only 0xFF bytes keeps the whole value.
pub fn cap_stat_max(value: StatScalar, cap: Option<usize>) -> StatScalar {
    let Some(cap) = cap else {
        return value;
    };
    match value {
        StatScalar::Utf8(s) if s.len() > cap => StatScalar::Utf8(utf8_upper_bound(s, cap)),
        StatScalar::LargeUtf8(s) if s.len() > cap => {
            StatScalar::LargeUtf8(utf8_upper_bound(s, cap))
        }
        StatScalar::Binary(b) if b.len() > cap => StatScalar::Binary(binary_upper_bound(b, cap)),
        other => other,
    }
}

fn utf8_upper_bound(value: String, cap: usize) -> String {
    const TOP: char = '\u{10FFFF}';
    let prefix = utf8_prefix(&value, cap.saturating_sub(TOP.len_utf8()));
    match value[prefix.len()..].chars().next() {
        Some(next) if next != TOP => {
            let mut bound = String::with_capacity(prefix.len() + TOP.len_utf8());
            bound.push_str(prefix);
            bound.push(TOP);
            bound
        }
        _ => value,
    }
}

fn binary_upper_bound(value: Vec<u8>, cap: usize) -> Vec<u8> {
    let mut prefix = value[..cap].to_vec();
    while let Some(last) = prefix.pop() {
        if last < u8::MAX {
            prefix.push(last + 1);
            return prefix;
        }
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(start: u64, end: u64) -> SearchEventRange {
        SearchEventRange::new(start, end)
    }

    #[test]
    fn adjacent_ranges_merge_and_gaps_stay() {
        let mut ranges = vec![r(0, 10), r(10, 11), r(11, 12), r(13, 14), r(14, 20)];
        assert!(merge_adjacent_ranges(&mut ranges));
        assert_eq!(ranges, vec![r(0, 12), r(13, 20)]);
        assert!(!merge_adjacent_ranges(&mut ranges));
        let mut single = vec![r(4, 5)];
        assert!(!merge_adjacent_ranges(&mut single));
    }

    #[test]
    fn a_corrupt_list_is_never_repaired() {
        for corrupt in [
            vec![r(0, 2), r(1, 3)],
            vec![r(5, 6), r(0, 1), r(1, 2)],
            vec![r(3, 3), r(3, 4)],
        ] {
            let mut ranges = corrupt.clone();
            assert!(!merge_adjacent_ranges(&mut ranges));
            assert_eq!(ranges, corrupt);
        }
    }

    #[test]
    fn same_events_below_accepts_merges_and_appends_only() {
        let captured = vec![r(1, 2), r(2, 3), r(5, 6)];
        // Unchanged, merged, merged and extended by new events.
        assert!(same_events_below(&captured, &captured, 6));
        assert!(same_events_below(&captured, &[r(1, 3), r(5, 6)], 6));
        assert!(same_events_below(&captured, &[r(1, 3), r(5, 8)], 6));
        assert!(same_events_below(
            &captured,
            &[r(1, 3), r(5, 6), r(7, 9)],
            6
        ));
        // A captured event lost, or an old event added.
        assert!(!same_events_below(&captured, &[r(1, 3)], 6));
        assert!(!same_events_below(&captured, &[r(1, 6)], 6));
        assert!(!same_events_below(&captured, &[r(0, 3), r(5, 6)], 6));
        // A captured range above its own frontier is not a valid capture.
        assert!(!same_events_below(&[r(5, 7)], &[r(5, 7)], 6));
        assert!(same_events_below(&[], &[r(6, 9)], 6));
        assert!(!same_events_below(&[], &[r(5, 9)], 6));
    }

    #[test]
    fn events_from_matches_the_appended_suffix() {
        let unmerged = vec![r(0, 1), r(1, 2), r(4, 5), r(5, 6), r(6, 7)];
        assert_eq!(events_from(&unmerged, 5), vec![r(5, 6), r(6, 7)]);
        let mut merged = unmerged.clone();
        merge_adjacent_ranges(&mut merged);
        assert_eq!(merged, vec![r(0, 2), r(4, 7)]);
        assert_eq!(events_from(&merged, 5), vec![r(5, 7)]);
        assert_eq!(
            event_set(&events_from(&merged, 5)),
            event_set(&events_from(&unmerged, 5))
        );
        assert!(events_from(&merged, 7).is_empty());
    }

    /// Random flush/compaction mixes: a merged list and the 3.6 append-only
    /// list always describe the same events, and every derived value (the
    /// rebased suffix of a base compaction, a flush's new event) agrees.
    #[test]
    fn random_flush_and_compaction_mixes_keep_coverage_equal() {
        let mut seed = 0x5eed_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..400 {
            let mut reference: Vec<SearchEventRange> = Vec::new();
            let mut merged: Vec<SearchEventRange> = Vec::new();
            let mut frontier = 0u64;
            for _ in 0..(next() % 300) {
                match next() % 10 {
                    // Empty flush: one new proven-empty event.
                    0..=5 => {
                        let event = r(frontier, frontier + 1);
                        frontier += 1;
                        reference.push(event);
                        merged.push(event);
                        merge_adjacent_ranges(&mut merged);
                    }
                    // Flush with a segment: the event is owned elsewhere.
                    6 | 7 => frontier += 1,
                    // Base compaction captured at a random earlier frontier:
                    // the base owns everything below, the suffix survives.
                    8 => {
                        let captured = next() % (frontier + 1);
                        let start = reference
                            .iter()
                            .position(|range| range.start >= captured)
                            .unwrap_or(reference.len());
                        // Under append-only the captured prefix is exactly
                        // the ranges below the captured frontier; models a
                        // capture that landed on a range boundary.
                        if reference[..start].iter().any(|range| range.end > captured) {
                            continue;
                        }
                        reference = reference[start..].to_vec();
                        merged = events_from(&merged, captured);
                        merge_adjacent_ranges(&mut merged);
                    }
                    // Empty delta-run compaction: owned events become
                    // proven empty (3.6 already merges with a union here).
                    _ => {
                        if frontier == 0 {
                            continue;
                        }
                        let at = next() % frontier;
                        let covered = event_set(&reference)
                            .iter()
                            .any(|range| range.start <= at && at < range.end);
                        if !covered {
                            reference = event_set(
                                &reference
                                    .iter()
                                    .copied()
                                    .chain([r(at, at + 1)])
                                    .collect::<Vec<_>>(),
                            );
                            merged = event_set(
                                &merged
                                    .iter()
                                    .copied()
                                    .chain([r(at, at + 1)])
                                    .collect::<Vec<_>>(),
                            );
                        }
                    }
                }
                assert_eq!(event_set(&reference), event_set(&merged));
                // Merged is maximal: no two ranges touch.
                assert!(merged.windows(2).all(|pair| pair[0].end < pair[1].start));
                assert!(merged.len() <= reference.len().max(1));
                for at in [0, frontier / 2, frontier] {
                    assert_eq!(
                        event_set(&events_from(&reference, at)),
                        event_set(&events_from(&merged, at))
                    );
                }
            }
        }
    }

    #[test]
    fn short_values_and_other_types_are_untouched() {
        let cap = Some(64);
        for value in [
            StatScalar::Utf8("x".repeat(64)),
            StatScalar::Binary(vec![7; 64]),
            StatScalar::Int64(9),
            StatScalar::Float64(1.5),
            StatScalar::Bool(true),
        ] {
            assert_eq!(cap_stat_min(value.clone(), cap), value);
            assert_eq!(cap_stat_max(value.clone(), cap), value);
        }
        let long = StatScalar::Utf8("y".repeat(500));
        assert_eq!(cap_stat_min(long.clone(), None), long);
        assert_eq!(cap_stat_max(long.clone(), None), long);
    }

    fn utf8(s: &StatScalar) -> &str {
        match s {
            StatScalar::Utf8(s) | StatScalar::LargeUtf8(s) => s,
            other => panic!("not text: {other:?}"),
        }
    }

    /// Non-ASCII at every position around the cut (ñ at byte 63, emoji at
    /// 62-65, U+10FFFF as the next character): never a panic, always a
    /// valid string, always `min <= v <= max` for every value sharing the
    /// prefix.
    #[test]
    fn multibyte_text_is_cut_on_a_boundary_and_stays_a_bound() {
        let cap = Some(64);
        let fillers = ["", "a", "ab", "abc"];
        let chars = ['ñ', '€', '😀', '\u{10FFFF}', 'z', '\u{7FF}', '\u{FFFF}'];
        let mut checked = 0;
        for lead in 55..70 {
            for filler in fillers {
                for c in chars {
                    for tail in ["", "tail", "\u{10FFFF}\u{10FFFF}", "ñññ"] {
                        let mut value = "a".repeat(lead);
                        value.push_str(filler);
                        value.push(c);
                        value.push_str(tail);
                        let min = cap_stat_min(StatScalar::Utf8(value.clone()), cap);
                        let max = cap_stat_max(StatScalar::Utf8(value.clone()), cap);
                        let (min, max) = (utf8(&min), utf8(&max));
                        assert!(min.len() <= 64, "{value:?}");
                        assert!(min <= value.as_str(), "{value:?}");
                        assert!(max >= value.as_str(), "{value:?}");
                        if max != value {
                            assert!(max.len() <= 64, "{value:?} -> {max:?}");
                            // Every value sharing the kept prefix is below it.
                            let prefix = &max[..max.len() - 4];
                            for c in ['\u{10FFFE}', 'ÿ', '😀', 'z'] {
                                let mut sibling = prefix.to_string();
                                sibling.push(c);
                                sibling.push_str("\u{10FFFF}\u{10FFFF}");
                                assert!(sibling.as_str() < max, "{sibling:?} vs {max:?}");
                            }
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 1000);
        // The bound is the whole value when the next character is U+10FFFF.
        let mut top = "b".repeat(60);
        top.push('\u{10FFFF}');
        top.push_str("more");
        assert_eq!(utf8(&cap_stat_max(StatScalar::Utf8(top.clone()), cap)), top);
        // LargeUtf8 follows the same rule.
        let large = StatScalar::LargeUtf8("ñ".repeat(100));
        assert!(utf8(&cap_stat_min(large.clone(), cap)).len() <= 64);
        assert!(utf8(&cap_stat_max(large, cap)).ends_with('\u{10FFFF}'));
    }

    #[test]
    fn binary_bounds_hold() {
        let cap = Some(64);
        let mut value = vec![1u8; 100];
        value[63] = 0xFF;
        value[62] = 0x10;
        let StatScalar::Binary(min) = cap_stat_min(StatScalar::Binary(value.clone()), cap) else {
            panic!()
        };
        let StatScalar::Binary(max) = cap_stat_max(StatScalar::Binary(value.clone()), cap) else {
            panic!()
        };
        assert_eq!(min, value[..64].to_vec());
        assert!(min <= value && max > value);
        assert_eq!(max.len(), 63);
        assert_eq!(max[62], 0x11);
        let mut sibling = value[..64].to_vec();
        sibling.extend_from_slice(&[0xFF; 40]);
        assert!(max > sibling);
        // All 0xFF: no shorter bound exists, the value is kept.
        let ones = vec![0xFFu8; 80];
        assert_eq!(
            cap_stat_max(StatScalar::Binary(ones.clone()), cap),
            StatScalar::Binary(ones)
        );
    }

    #[test]
    fn tiny_caps_are_raised() {
        assert_eq!(effective_cap(3), Some(8));
        assert_eq!(effective_cap(64), Some(64));
        assert_eq!(effective_cap(0), None);
    }
}

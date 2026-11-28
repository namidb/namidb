//! Row-pipeline switches for the 3.6 executor changes that move rows and
//! values instead of copying them: consuming projections, liveness-pruned
//! UNWIND rows, FOREACH scopes restricted to what the body reads, list-loop
//! scopes and in-place `reduce` accumulation.
//!
//! All of them return exactly the rows the copying paths return.
//! `NAMIDB_ROW_PIPELINE=legacy` (or `0` / `off`) restores the 3.5.4 copying
//! paths process-wide; tests flip one thread with
//! [`set_row_pipeline_for_tests`] for differential runs.

use std::cell::Cell;
use std::sync::OnceLock;

/// Environment switch; anything but `legacy` / `0` / `off` / `false` is on.
pub const ROW_PIPELINE_ENV: &str = "NAMIDB_ROW_PIPELINE";

thread_local! {
    static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

fn parse(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|raw| raw.trim().to_ascii_lowercase()).as_deref(),
        Some("legacy" | "0" | "off" | "false" | "3.5.4")
    )
}

/// Whether the 3.6 row-moving paths are on for this thread.
#[inline]
pub fn row_pipeline_enabled() -> bool {
    if let Some(forced) = OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse(std::env::var(ROW_PIPELINE_ENV).ok().as_deref()))
}

/// Force the row pipeline on or off for the calling thread (`None` restores
/// the process setting). Test-only in spirit: a statement executed on a
/// current-thread runtime sees the override throughout.
pub fn set_row_pipeline_for_tests(enabled: Option<bool>) {
    OVERRIDE.with(|cell| cell.set(enabled));
}

/// Keyset pagination switch: `ORDER BY n.key` with range bounds on the
/// indexed String key (`WHERE n.key > $last`) enters the ordered index at
/// the bound instead of scanning the label. `legacy` / `0` / `off` restores
/// the 3.5.4 scan.
pub const KEYSET_SEEK_ENV: &str = "NAMIDB_KEYSET_SEEK";

thread_local! {
    static KEYSET_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether the keyset route is on for this thread.
#[inline]
pub fn keyset_enabled() -> bool {
    if let Some(forced) = KEYSET_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse(std::env::var(KEYSET_SEEK_ENV).ok().as_deref()))
}

/// Force the keyset route on or off for the calling thread (`None` restores
/// the process setting), for differential tests.
pub fn set_keyset_for_tests(enabled: Option<bool>) {
    KEYSET_OVERRIDE.with(|cell| cell.set(enabled));
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn env_values() {
        assert!(parse(None));
        assert!(parse(Some("on")));
        assert!(parse(Some("1")));
        assert!(!parse(Some("legacy")));
        assert!(!parse(Some(" OFF ")));
        assert!(!parse(Some("0")));
    }
}

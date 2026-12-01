//! Cypher temporal values and functions beyond the DATE / DATETIME
//! constructors: DURATION, TIME / LOCALTIME, temporal arithmetic, component
//! accessors (`d.year`, `dur.days`, `dt.epochSeconds`), the map and extended
//! string forms of the constructors, and the `duration.*`, `date.*`,
//! `datetime.*` helpers. Neo4j 5 semantics are the reference.
//!
//! Storage keeps its existing value set: a DURATION or TIME written as a
//! property is stored as its ISO-8601 string (re-read it with
//! `duration(n.p)` / `time(n.p)`), so no on-disk format changes.
//!
//! Escape hatch: `NAMIDB_CYPHER_VALUE_FUNCTIONS=0` turns every function,
//! accessor and operator added here off again (the 3.5.5 behaviour: unknown
//! function errors, NULL accessors, type errors for temporal arithmetic).

use std::collections::BTreeMap;
use std::sync::OnceLock;

use chrono::{Datelike, Months, NaiveDate, NaiveDateTime, NaiveTime, Timelike};

use super::expr::EvalError;
use super::value::RuntimeValue;
use crate::parser::{BinaryOp, SourceSpan};

pub const NANOS_PER_SECOND: i64 = 1_000_000_000;
const SECONDS_PER_DAY: i64 = 86_400;
pub const NANOS_PER_DAY: i64 = SECONDS_PER_DAY * NANOS_PER_SECOND;
/// Average Gregorian month in days (365.2425 / 12): the carry Neo4j uses for
/// the fractional part of a month.
const AVG_DAYS_PER_MONTH: f64 = 30.436875;
/// `NaiveDate::num_days_from_ce` of 1970-01-01.
const EPOCH_DAYS_FROM_CE: i32 = 719_163;

fn env_off(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

/// `NAMIDB_CYPHER_VALUE_FUNCTIONS` (default on): the 3.6 value functions
/// (duration, time, point, the extra math set), temporal arithmetic and
/// component accessors. Off restores the 3.5.5 behaviour.
pub fn value_functions_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !env_off("NAMIDB_CYPHER_VALUE_FUNCTIONS"))
}

/// `NAMIDB_JSON_TEMPORAL_LEGACY` (default off): when on, JSON transports
/// render DATE as the 3.5.5 day count (`"20782"`) instead of ISO-8601.
pub fn json_temporal_legacy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("NAMIDB_JSON_TEMPORAL_LEGACY"))
}

// ───────────────────────────── DURATION ─────────────────────────────

/// Cypher DURATION: Neo4j's four independent components. `nanos` is always
/// normalised into `0..1_000_000_000`, its sign carried by `seconds`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CypherDuration {
    pub months: i64,
    pub days: i64,
    pub seconds: i64,
    pub nanos: i32,
}

impl CypherDuration {
    /// From the four Bolt components; `nanos` may be any value (it is
    /// normalised into `seconds`).
    pub fn from_components(months: i64, days: i64, seconds: i64, nanos: i64) -> Option<Self> {
        Self::from_total_nanos(
            months,
            days,
            seconds as i128 * NANOS_PER_SECOND as i128 + nanos as i128,
        )
    }

    fn from_total_nanos(months: i64, days: i64, total: i128) -> Option<Self> {
        let seconds = i64::try_from(total.div_euclid(NANOS_PER_SECOND as i128)).ok()?;
        let nanos = total.rem_euclid(NANOS_PER_SECOND as i128) as i32;
        Some(Self {
            months,
            days,
            seconds,
            nanos,
        })
    }

    pub fn total_nanos(&self) -> i128 {
        self.seconds as i128 * NANOS_PER_SECOND as i128 + self.nanos as i128
    }

    pub fn negate(&self) -> Option<Self> {
        Self::from_total_nanos(
            self.months.checked_neg()?,
            self.days.checked_neg()?,
            -self.total_nanos(),
        )
    }

    pub fn checked_add(&self, other: &Self) -> Option<Self> {
        Self::from_total_nanos(
            self.months.checked_add(other.months)?,
            self.days.checked_add(other.days)?,
            self.total_nanos() + other.total_nanos(),
        )
    }

    /// Multiply (or divide, with `factor = 1/d`) every component, cascading
    /// fractional months into days and fractional days into seconds.
    fn scale_f64(&self, factor: f64) -> Option<Self> {
        DurationAcc {
            months_frac: self.months as f64 * factor,
            days_frac: self.days as f64 * factor,
            nanos_frac: self.total_nanos() as f64 * factor,
            ..DurationAcc::default()
        }
        .finish()
    }

    fn scale_int(&self, factor: i64) -> Option<Self> {
        Self::from_total_nanos(
            self.months.checked_mul(factor)?,
            self.days.checked_mul(factor)?,
            self.total_nanos().checked_mul(factor as i128)?,
        )
    }

    /// ISO-8601 rendering, Neo4j style: `P1Y2M3DT4H5M6.5S`, `PT0S` for zero.
    pub fn to_iso(&self) -> String {
        let mut out = String::from("P");
        let years = self.months / 12;
        let months = self.months % 12;
        if years != 0 {
            out.push_str(&format!("{years}Y"));
        }
        if months != 0 {
            out.push_str(&format!("{months}M"));
        }
        if self.days != 0 {
            out.push_str(&format!("{}D", self.days));
        }
        let total = self.total_nanos();
        if total != 0 {
            out.push('T');
            let sign = if total < 0 { "-" } else { "" };
            let abs = total.unsigned_abs();
            let ns = NANOS_PER_SECOND as u128;
            let hours = abs / (3600 * ns);
            let minutes = (abs / (60 * ns)) % 60;
            let secs = (abs / ns) % 60;
            let frac = abs % ns;
            if hours != 0 {
                out.push_str(&format!("{sign}{hours}H"));
            }
            if minutes != 0 {
                out.push_str(&format!("{sign}{minutes}M"));
            }
            if secs != 0 || frac != 0 {
                out.push_str(&format!("{sign}{secs}{}S", fraction_suffix(frac as i64)));
            }
        }
        if out == "P" {
            out.push_str("T0S");
        }
        out
    }

    fn accessor(&self, key: &str) -> Option<RuntimeValue> {
        let n = self.nanos as i64;
        let int = |v: i64| Some(RuntimeValue::Integer(v));
        let wide = |v: i128| i64::try_from(v).ok().map(RuntimeValue::Integer);
        match key {
            "years" => int(self.months / 12),
            "quarters" => int(self.months / 3),
            "months" => int(self.months),
            "weeks" => int(self.days / 7),
            "days" => int(self.days),
            "hours" => int(self.seconds / 3600),
            "minutes" => int(self.seconds / 60),
            "seconds" => int(self.seconds),
            "milliseconds" => wide(self.seconds as i128 * 1_000 + (n / 1_000_000) as i128),
            "microseconds" => wide(self.seconds as i128 * 1_000_000 + (n / 1_000) as i128),
            "nanoseconds" => wide(self.total_nanos()),
            "quartersofyear" => int((self.months / 3) % 4),
            "monthsofquarter" => int(self.months % 3),
            "monthsofyear" => int(self.months % 12),
            "daysofweek" => int(self.days % 7),
            "minutesofhour" => int((self.seconds / 60) % 60),
            "secondsofminute" => int(self.seconds % 60),
            "millisecondsofsecond" => int(n / 1_000_000),
            "microsecondsofsecond" => int(n / 1_000),
            "nanosecondsofsecond" => int(n),
            _ => None,
        }
    }
}

/// `.123` style suffix for a nanosecond fraction, trailing zeros trimmed;
/// empty for zero.
fn fraction_suffix(frac_nanos: i64) -> String {
    if frac_nanos == 0 {
        return String::new();
    }
    let digits = format!("{frac_nanos:09}");
    format!(".{}", digits.trim_end_matches('0'))
}

/// A duration component as given: an integer stays exact; a float splits
/// into its whole part (exact) and a fractional remainder that cascades.
#[derive(Clone, Copy)]
enum Num {
    Int(i64),
    Float(f64),
}

#[derive(Clone, Copy)]
enum Unit {
    Months(i64),
    Days(i64),
    Nanos(i64),
}

fn unit_for(key: &str) -> Option<Unit> {
    Some(match key {
        "years" => Unit::Months(12),
        "quarters" => Unit::Months(3),
        "months" => Unit::Months(1),
        "weeks" => Unit::Days(7),
        "days" => Unit::Days(1),
        "hours" => Unit::Nanos(3_600 * NANOS_PER_SECOND),
        "minutes" => Unit::Nanos(60 * NANOS_PER_SECOND),
        "seconds" => Unit::Nanos(NANOS_PER_SECOND),
        "milliseconds" => Unit::Nanos(1_000_000),
        "microseconds" => Unit::Nanos(1_000),
        "nanoseconds" => Unit::Nanos(1),
        _ => return None,
    })
}

#[derive(Default)]
struct DurationAcc {
    months: i128,
    months_frac: f64,
    days: i128,
    days_frac: f64,
    nanos: i128,
    nanos_frac: f64,
}

impl DurationAcc {
    fn add(&mut self, unit: Unit, value: Num) -> Option<()> {
        let (whole, frac) = match value {
            Num::Int(n) => (n as i128, 0.0),
            Num::Float(f) => {
                if !f.is_finite() || f.abs() >= 9.0e18 {
                    return None;
                }
                let whole = f.trunc();
                (whole as i128, f - whole)
            }
        };
        match unit {
            Unit::Months(k) => {
                self.months = self.months.checked_add(whole.checked_mul(k as i128)?)?;
                self.months_frac += frac * k as f64;
            }
            Unit::Days(k) => {
                self.days = self.days.checked_add(whole.checked_mul(k as i128)?)?;
                self.days_frac += frac * k as f64;
            }
            Unit::Nanos(k) => {
                self.nanos = self.nanos.checked_add(whole.checked_mul(k as i128)?)?;
                self.nanos_frac += frac * k as f64;
            }
        }
        Some(())
    }

    fn finish(mut self) -> Option<CypherDuration> {
        let carry = |frac: f64| -> Option<(i128, f64)> {
            if !frac.is_finite() || frac.abs() >= 9.0e18 {
                return None;
            }
            let whole = frac.trunc();
            Some((whole as i128, frac - whole))
        };
        let (whole, rest) = carry(self.months_frac)?;
        self.months = self.months.checked_add(whole)?;
        self.days_frac += rest * AVG_DAYS_PER_MONTH;
        let (whole, rest) = carry(self.days_frac)?;
        self.days = self.days.checked_add(whole)?;
        self.nanos_frac += rest * NANOS_PER_DAY as f64;
        let (whole, rest) = carry(self.nanos_frac)?;
        self.nanos = self.nanos.checked_add(whole + rest.round() as i128)?;
        CypherDuration::from_total_nanos(
            i64::try_from(self.months).ok()?,
            i64::try_from(self.days).ok()?,
            self.nanos,
        )
    }
}

fn duration_from_map(
    map: &BTreeMap<String, RuntimeValue>,
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    let mut acc = DurationAcc::default();
    for (key, value) in map {
        let Some(unit) = unit_for(key.to_ascii_lowercase().as_str()) else {
            return Err(EvalError::new(
                format!("duration(): unknown component `{key}`"),
                span,
            ));
        };
        let num = match value {
            RuntimeValue::Null => continue,
            RuntimeValue::Integer(n) => Num::Int(*n),
            RuntimeValue::Float(f) => Num::Float(*f),
            other => {
                return Err(EvalError::new(
                    format!(
                        "duration(): component `{key}` must be a number, got {}",
                        other.type_name()
                    ),
                    span,
                ))
            }
        };
        acc.add(unit, num)
            .ok_or_else(|| overflow("duration()", span))?;
    }
    acc.finish()
        .map(|d| RuntimeValue::Duration(Box::new(d)))
        .ok_or_else(|| overflow("duration()", span))
}

fn overflow(what: &str, span: SourceSpan) -> EvalError {
    EvalError::new(format!("{what}: value out of range"), span)
}

/// Parse an ISO-8601 duration: `P[nY][nM][nW][nD][T[nH][nM][nS]]`, every
/// number optionally signed and fractional (`PT1.5S`, `P-1D`), with an
/// optional leading sign that negates the whole duration.
pub fn parse_iso_duration(text: &str) -> Option<CypherDuration> {
    let s = text.trim();
    let (negate, s) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let s = s.strip_prefix(['P', 'p'])?;
    let mut acc = DurationAcc::default();
    let mut in_time = false;
    let mut any = false;
    let mut after_t = false;
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if matches!(bytes[i], b'T' | b't') {
            if in_time {
                return None;
            }
            in_time = true;
            after_t = true;
            i += 1;
            continue;
        }
        let start = i;
        if matches!(bytes[i], b'-' | b'+') {
            i += 1;
        }
        let digits_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let mut is_frac = false;
        if i < bytes.len() && matches!(bytes[i], b'.' | b',') {
            is_frac = true;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i == digits_start || i >= bytes.len() {
            return None;
        }
        let number = s[start..i].replace(',', ".");
        let num = if is_frac {
            Num::Float(number.parse::<f64>().ok()?)
        } else {
            Num::Int(number.parse::<i64>().ok()?)
        };
        let unit = match (in_time, bytes[i].to_ascii_uppercase()) {
            (false, b'Y') => Unit::Months(12),
            (false, b'M') => Unit::Months(1),
            (false, b'W') => Unit::Days(7),
            (false, b'D') => Unit::Days(1),
            (true, b'H') => Unit::Nanos(3_600 * NANOS_PER_SECOND),
            (true, b'M') => Unit::Nanos(60 * NANOS_PER_SECOND),
            (true, b'S') => Unit::Nanos(NANOS_PER_SECOND),
            _ => return None,
        };
        acc.add(unit, num)?;
        any = true;
        after_t = false;
        i += 1;
    }
    if !any || after_t {
        return None;
    }
    let d = acc.finish()?;
    if negate {
        d.negate()
    } else {
        Some(d)
    }
}

// ───────────────────────────── conversions ─────────────────────────────

pub fn date_from_days(days: i32) -> Option<NaiveDate> {
    NaiveDate::from_num_days_from_ce_opt(days.checked_add(EPOCH_DAYS_FROM_CE)?)
}

pub fn days_of(date: NaiveDate) -> i32 {
    date.num_days_from_ce() - EPOCH_DAYS_FROM_CE
}

fn ndt_from_micros(micros: i64) -> Option<NaiveDateTime> {
    chrono::DateTime::from_timestamp_micros(micros).map(|dt| dt.naive_utc())
}

fn micros_of(ndt: NaiveDateTime) -> i64 {
    ndt.and_utc().timestamp_micros()
}

/// ISO-8601 calendar date (`2026-11-25`) for a day count; the raw count when
/// it is outside chrono's range.
pub fn date_to_iso(days: i32) -> String {
    match date_from_days(days) {
        Some(d) => d.format("%Y-%m-%d").to_string(),
        None => days.to_string(),
    }
}

fn offset_to_string(offset: i32) -> String {
    if offset == 0 {
        return "Z".to_string();
    }
    let sign = if offset < 0 { '-' } else { '+' };
    let abs = offset.unsigned_abs();
    let (h, m, s) = (abs / 3600, (abs / 60) % 60, abs % 60);
    if s == 0 {
        format!("{sign}{h:02}:{m:02}")
    } else {
        format!("{sign}{h:02}:{m:02}:{s:02}")
    }
}

/// ISO-8601 time of day (`10:15:30.5`), with `Z` / `+02:00` when the value
/// carries an offset (TIME) and none for LOCALTIME.
pub fn time_to_iso(nanos: i64, offset: Option<i32>) -> String {
    let n = nanos.rem_euclid(NANOS_PER_DAY);
    let secs = n / NANOS_PER_SECOND;
    let mut out = format!(
        "{:02}:{:02}:{:02}{}",
        secs / 3600,
        (secs / 60) % 60,
        secs % 60,
        fraction_suffix(n % NANOS_PER_SECOND)
    );
    if let Some(off) = offset {
        out.push_str(&offset_to_string(off));
    }
    out
}

/// RFC 3339 rendering of a UTC datetime (`2026-11-25T10:00:00+00:00`, the
/// HTTP transport's existing form).
pub fn datetime_to_iso(micros: i64) -> Option<String> {
    chrono::DateTime::<chrono::Utc>::from_timestamp_micros(micros).map(|dt| dt.to_rfc3339())
}

/// ISO rendering of the temporal values a JSON transport shows as a string
/// (DATE, TIME, DURATION). `None` for everything else.
pub fn render_iso(v: &RuntimeValue) -> Option<String> {
    match v {
        RuntimeValue::Date(days) => Some(date_to_iso(*days)),
        RuntimeValue::Time { nanos, offset } => Some(time_to_iso(*nanos, *offset)),
        RuntimeValue::Duration(d) => Some(d.to_iso()),
        _ => None,
    }
}

/// `+02:00`, `-0530`, `+02`, `Z`, `UTC` → offset seconds. Named zones are not
/// supported (no zone database is bundled).
pub fn parse_offset(text: &str) -> Option<i32> {
    let s = text.trim();
    if s.eq_ignore_ascii_case("z") || s.eq_ignore_ascii_case("utc") || s.eq_ignore_ascii_case("gmt")
    {
        return Some(0);
    }
    let sign = match s.as_bytes().first()? {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let digits: String = s[1..].chars().filter(|c| *c != ':').collect();
    if !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (h, m, sec) = match digits.len() {
        2 => (digits[0..2].parse::<i32>().ok()?, 0, 0),
        4 => (
            digits[0..2].parse::<i32>().ok()?,
            digits[2..4].parse::<i32>().ok()?,
            0,
        ),
        6 => (
            digits[0..2].parse::<i32>().ok()?,
            digits[2..4].parse::<i32>().ok()?,
            digits[4..6].parse::<i32>().ok()?,
        ),
        _ => return None,
    };
    if h > 18 || m > 59 || sec > 59 {
        return None;
    }
    Some(sign * (h * 3600 + m * 60 + sec))
}

/// Calendar date in any of the ISO forms Neo4j accepts: `2015-07-21`,
/// `20150721`, `2015-07`, `201507`, `2015`, `2015-W30-2`, `2015W302`,
/// `2015-W30`, `2015-202`, `2015202`, `2015-Q2-60`.
pub fn parse_date_str(text: &str) -> Option<NaiveDate> {
    let s = text.trim();
    let digits_only = |t: &str| !t.is_empty() && t.chars().all(|c| c.is_ascii_digit());
    let (year_txt, rest) = if s.len() >= 4 {
        let (sign, body) = match s.as_bytes()[0] {
            b'+' | b'-' => (&s[..1], &s[1..]),
            _ => ("", s),
        };
        // `get` keeps a multi-byte character from splitting the slice.
        let (head, tail) = (body.get(..4)?, body.get(4..)?);
        if !digits_only(head) {
            return None;
        }
        (format!("{sign}{head}"), tail)
    } else {
        return None;
    };
    let year: i32 = year_txt.parse().ok()?;
    let rest = rest.strip_prefix('-').unwrap_or(rest);
    if rest.is_empty() {
        return NaiveDate::from_ymd_opt(year, 1, 1);
    }
    if let Some(week_part) = rest.strip_prefix(['W', 'w']) {
        let week_part = week_part.replace('-', "");
        if !digits_only(&week_part) {
            return None;
        }
        let (week, dow) = match week_part.len() {
            2 => (week_part.parse::<u32>().ok()?, 1),
            3 => (
                week_part[..2].parse::<u32>().ok()?,
                week_part[2..].parse::<u32>().ok()?,
            ),
            _ => return None,
        };
        return NaiveDate::from_isoywd_opt(year, week, weekday_from_number(dow)?);
    }
    if let Some(q_part) = rest.strip_prefix(['Q', 'q']) {
        let mut parts = q_part.splitn(2, '-');
        let quarter: u32 = parts.next()?.parse().ok()?;
        let doq: u32 = match parts.next() {
            Some(t) => t.parse().ok()?,
            None => 1,
        };
        return date_from_quarter(year, quarter, doq);
    }
    let compact = rest.replace('-', "");
    if !digits_only(&compact) {
        return None;
    }
    match (compact.len(), rest.contains('-')) {
        (2, _) => NaiveDate::from_ymd_opt(year, compact.parse().ok()?, 1),
        (3, _) => NaiveDate::from_yo_opt(year, compact.parse().ok()?),
        (4, _) => {
            NaiveDate::from_ymd_opt(year, compact[..2].parse().ok()?, compact[2..].parse().ok()?)
        }
        _ => None,
    }
}

fn weekday_from_number(n: u32) -> Option<chrono::Weekday> {
    use chrono::Weekday::*;
    Some(match n {
        1 => Mon,
        2 => Tue,
        3 => Wed,
        4 => Thu,
        5 => Fri,
        6 => Sat,
        7 => Sun,
        _ => return None,
    })
}

fn date_from_quarter(year: i32, quarter: u32, day_of_quarter: u32) -> Option<NaiveDate> {
    if !(1..=4).contains(&quarter) || day_of_quarter == 0 {
        return None;
    }
    let start = NaiveDate::from_ymd_opt(year, (quarter - 1) * 3 + 1, 1)?;
    let next = if quarter == 4 {
        NaiveDate::from_ymd_opt(year + 1, 1, 1)?
    } else {
        NaiveDate::from_ymd_opt(year, quarter * 3 + 1, 1)?
    };
    let date = start.checked_add_days(chrono::Days::new(day_of_quarter as u64 - 1))?;
    (date < next).then_some(date)
}

/// Time of day with an optional offset: `10:15`, `10:15:30`, `10:15:30.123`,
/// `101530`, `10`, each optionally followed by `Z` / `+01:00`.
pub fn parse_time_str(text: &str) -> Option<(i64, Option<i32>)> {
    let s = text.trim();
    if s.contains('[') {
        return None;
    }
    let split = s
        .char_indices()
        .find(|(i, c)| *i > 0 && matches!(c, 'Z' | 'z' | '+' | '-'))
        .map(|(i, _)| i);
    let (clock, offset) = match split {
        Some(i) => (&s[..i], Some(parse_offset(&s[i..])?)),
        None => (s, None),
    };
    let (main, frac) = match clock.find(['.', ',']) {
        Some(i) => (&clock[..i], Some(&clock[i + 1..])),
        None => (clock, None),
    };
    let compact: String = main.chars().filter(|c| *c != ':').collect();
    if compact.is_empty() || !compact.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (h, m, sec) = match compact.len() {
        2 => (compact.parse::<i64>().ok()?, 0, 0),
        4 => (
            compact[..2].parse::<i64>().ok()?,
            compact[2..].parse::<i64>().ok()?,
            0,
        ),
        6 => (
            compact[..2].parse::<i64>().ok()?,
            compact[2..4].parse::<i64>().ok()?,
            compact[4..].parse::<i64>().ok()?,
        ),
        _ => return None,
    };
    if h > 23 || m > 59 || sec > 59 {
        return None;
    }
    let mut frac_nanos = 0i64;
    if let Some(f) = frac {
        if f.is_empty() || f.len() > 9 || !f.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        frac_nanos = format!("{f:0<9}").parse().ok()?;
    }
    Some((
        (h * 3600 + m * 60 + sec) * NANOS_PER_SECOND + frac_nanos,
        offset,
    ))
}

/// Date-time string: a date (any [`parse_date_str`] form), `T` or a space,
/// and a time with an optional offset; a bare date is midnight. Returns UTC
/// microseconds.
pub fn parse_datetime_str(text: &str) -> Option<i64> {
    let s = text.trim();
    let (date_txt, time_txt) = match s.find(['T', 't', ' ']) {
        Some(i) => (&s[..i], Some(&s[i + 1..])),
        None => (s, None),
    };
    let date = parse_date_str(date_txt)?;
    let (nanos, offset) = match time_txt {
        Some(t) => parse_time_str(t)?,
        None => (0, None),
    };
    let base = micros_of(date.and_hms_opt(0, 0, 0)?);
    let offset_micros = offset.unwrap_or(0) as i64 * 1_000_000;
    base.checked_add(nanos / 1_000)?.checked_sub(offset_micros)
}

fn now_micros() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0)
}

// ───────────────────────────── constructors ─────────────────────────────

fn want_i64(
    map: &BTreeMap<String, RuntimeValue>,
    key: &str,
    what: &str,
    span: SourceSpan,
) -> Result<Option<i64>, EvalError> {
    match map.get(key) {
        None | Some(RuntimeValue::Null) => Ok(None),
        Some(RuntimeValue::Integer(n)) => Ok(Some(*n)),
        Some(RuntimeValue::Float(f)) if f.fract() == 0.0 && f.is_finite() => Ok(Some(*f as i64)),
        Some(other) => Err(EvalError::new(
            format!(
                "{what}: `{key}` must be an integer, got {}",
                other.type_name()
            ),
            span,
        )),
    }
}

fn lower_keys(map: &BTreeMap<String, RuntimeValue>) -> BTreeMap<String, RuntimeValue> {
    map.iter()
        .map(|(k, v)| (k.to_ascii_lowercase(), v.clone()))
        .collect()
}

/// `ms`, `us`, `ns` fields as nanoseconds, saturating (user input may be
/// arbitrarily large; the callers range-check or overflow-check the result).
fn sub_second_nanos(ms: i64, us: i64, ns: i64) -> i64 {
    ms.saturating_mul(1_000_000)
        .saturating_add(us.saturating_mul(1_000))
        .saturating_add(ns)
}

fn check_keys(
    map: &BTreeMap<String, RuntimeValue>,
    allowed: &[&str],
    what: &str,
    span: SourceSpan,
) -> Result<(), EvalError> {
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(EvalError::new(
                format!("{what}: unknown field `{key}`"),
                span,
            ));
        }
    }
    Ok(())
}

fn range_u32(v: i64, what: &str, field: &str, span: SourceSpan) -> Result<u32, EvalError> {
    u32::try_from(v).map_err(|_| EvalError::new(format!("{what}: invalid `{field}` {v}"), span))
}

// Map keys are matched case-insensitively (`dayOfWeek` == `dayofweek`).
const DATE_KEYS: &[&str] = &[
    "year",
    "month",
    "day",
    "week",
    "dayofweek",
    "ordinalday",
    "quarter",
    "dayofquarter",
];
const TIME_KEYS: &[&str] = &[
    "hour",
    "minute",
    "second",
    "millisecond",
    "microsecond",
    "nanosecond",
];

/// The calendar part of a temporal map. `base` supplies defaults (the
/// `date:` field, or a datetime's own date).
fn date_part_from_map(
    map: &BTreeMap<String, RuntimeValue>,
    base: Option<NaiveDate>,
    what: &str,
    span: SourceSpan,
) -> Result<NaiveDate, EvalError> {
    let get = |k: &str| want_i64(map, k, what, span);
    let invalid = || EvalError::new(format!("{what}: invalid calendar date"), span);
    let week = get("week")?;
    let year = match (get("year")?, base) {
        (Some(y), _) => i32::try_from(y).map_err(|_| invalid())?,
        // With a `week`, the base supplies its ISO week-year.
        (None, Some(b)) if week.is_some() => b.iso_week().year(),
        (None, Some(b)) => b.year(),
        (None, None) => {
            return Err(EvalError::new(format!("{what}: `year` is required"), span));
        }
    };
    if let Some(week) = week {
        let dow = get("dayofweek")?.unwrap_or(1);
        return NaiveDate::from_isoywd_opt(
            year,
            range_u32(week, what, "week", span)?,
            weekday_from_number(range_u32(dow, what, "dayOfWeek", span)?).ok_or_else(invalid)?,
        )
        .ok_or_else(invalid);
    }
    if let Some(ordinal) = get("ordinalday")? {
        return NaiveDate::from_yo_opt(year, range_u32(ordinal, what, "ordinalDay", span)?)
            .ok_or_else(invalid);
    }
    if let Some(quarter) = get("quarter")? {
        let doq = get("dayofquarter")?.unwrap_or(1);
        return date_from_quarter(
            year,
            range_u32(quarter, what, "quarter", span)?,
            range_u32(doq, what, "dayOfQuarter", span)?,
        )
        .ok_or_else(invalid);
    }
    let month = get("month")?.unwrap_or_else(|| base.map_or(1, |b| b.month() as i64));
    let day = get("day")?.unwrap_or_else(|| base.map_or(1, |b| b.day() as i64));
    NaiveDate::from_ymd_opt(
        year,
        range_u32(month, what, "month", span)?,
        range_u32(day, what, "day", span)?,
    )
    .ok_or_else(invalid)
}

/// The clock part of a temporal map, as nanoseconds since midnight.
fn time_part_from_map(
    map: &BTreeMap<String, RuntimeValue>,
    base: Option<i64>,
    what: &str,
    span: SourceSpan,
) -> Result<i64, EvalError> {
    let get = |k: &str| want_i64(map, k, what, span);
    let base = base.unwrap_or(0);
    let base_secs = base / NANOS_PER_SECOND;
    let hour = get("hour")?.unwrap_or(base_secs / 3600);
    let minute = get("minute")?.unwrap_or((base_secs / 60) % 60);
    let second = get("second")?.unwrap_or(base_secs % 60);
    let sub = match (get("millisecond")?, get("microsecond")?, get("nanosecond")?) {
        (None, None, None) => base % NANOS_PER_SECOND,
        (ms, us, ns) => sub_second_nanos(ms.unwrap_or(0), us.unwrap_or(0), ns.unwrap_or(0)),
    };
    if !(0..24).contains(&hour)
        || !(0..60).contains(&minute)
        || !(0..60).contains(&second)
        || !(0..NANOS_PER_SECOND).contains(&sub)
    {
        return Err(EvalError::new(format!("{what}: invalid time of day"), span));
    }
    Ok((hour * 3600 + minute * 60 + second) * NANOS_PER_SECOND + sub)
}

fn timezone_from_map(
    map: &BTreeMap<String, RuntimeValue>,
    what: &str,
    span: SourceSpan,
) -> Result<Option<i32>, EvalError> {
    match map.get("timezone") {
        None | Some(RuntimeValue::Null) => Ok(None),
        Some(RuntimeValue::String(s)) => parse_offset(s).map(Some).ok_or_else(|| {
            EvalError::new(
                format!(
                    "{what}: unsupported timezone `{s}` (use an offset such as `+02:00` or `Z`)"
                ),
                span,
            )
        }),
        Some(other) => Err(EvalError::new(
            format!(
                "{what}: `timezone` must be a string, got {}",
                other.type_name()
            ),
            span,
        )),
    }
}

fn base_date(
    v: Option<&RuntimeValue>,
    what: &str,
    span: SourceSpan,
) -> Result<Option<NaiveDate>, EvalError> {
    match v {
        None | Some(RuntimeValue::Null) => Ok(None),
        Some(RuntimeValue::Date(d)) => Ok(date_from_days(*d)),
        Some(RuntimeValue::DateTime(m)) => Ok(ndt_from_micros(*m).map(|n| n.date())),
        Some(other) => Err(EvalError::new(
            format!(
                "{what}: `date` must be a date or datetime, got {}",
                other.type_name()
            ),
            span,
        )),
    }
}

fn base_time(
    v: Option<&RuntimeValue>,
    what: &str,
    span: SourceSpan,
) -> Result<Option<(i64, Option<i32>)>, EvalError> {
    match v {
        None | Some(RuntimeValue::Null) => Ok(None),
        Some(RuntimeValue::Time { nanos, offset }) => Ok(Some((*nanos, *offset))),
        Some(RuntimeValue::DateTime(m)) => {
            Ok(ndt_from_micros(*m).map(|n| (nanos_of_day(n.time()), Some(0))))
        }
        Some(other) => Err(EvalError::new(
            format!(
                "{what}: `time` must be a time or datetime, got {}",
                other.type_name()
            ),
            span,
        )),
    }
}

fn nanos_of_day(t: NaiveTime) -> i64 {
    t.num_seconds_from_midnight() as i64 * NANOS_PER_SECOND
        + (t.nanosecond() % 1_000_000_000) as i64
}

fn date_from_map(
    map: &BTreeMap<String, RuntimeValue>,
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    let what = "date()";
    let mut allowed: Vec<&str> = DATE_KEYS.to_vec();
    allowed.push("date");
    check_keys(map, &allowed, what, span)?;
    let base = base_date(map.get("date"), what, span)?;
    let date = date_part_from_map(map, base, what, span)?;
    Ok(RuntimeValue::Date(days_of(date)))
}

fn datetime_from_map(
    map: &BTreeMap<String, RuntimeValue>,
    local: bool,
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    let what = if local {
        "localdatetime()"
    } else {
        "datetime()"
    };
    let mut allowed: Vec<&str> = DATE_KEYS.iter().chain(TIME_KEYS).copied().collect();
    allowed.extend([
        "date",
        "time",
        "datetime",
        "timezone",
        "epochseconds",
        "epochmillis",
    ]);
    check_keys(map, &allowed, what, span)?;
    let get = |k: &str| want_i64(map, k, what, span);
    if let Some(secs) = get("epochseconds")? {
        let sub = sub_second_nanos(
            get("millisecond")?.unwrap_or(0),
            get("microsecond")?.unwrap_or(0),
            get("nanosecond")?.unwrap_or(0),
        );
        return secs
            .checked_mul(1_000_000)
            .and_then(|m| m.checked_add(sub / 1_000))
            .map(RuntimeValue::DateTime)
            .ok_or_else(|| overflow(what, span));
    }
    if let Some(ms) = get("epochmillis")? {
        let sub = sub_second_nanos(
            0,
            get("microsecond")?.unwrap_or(0),
            get("nanosecond")?.unwrap_or(0),
        );
        return ms
            .checked_mul(1_000)
            .and_then(|m| m.checked_add(sub / 1_000))
            .map(RuntimeValue::DateTime)
            .ok_or_else(|| overflow(what, span));
    }
    let whole_base = match map.get("datetime") {
        None | Some(RuntimeValue::Null) => None,
        Some(RuntimeValue::DateTime(m)) => ndt_from_micros(*m),
        Some(RuntimeValue::Date(d)) => date_from_days(*d).and_then(|d| d.and_hms_opt(0, 0, 0)),
        Some(other) => {
            return Err(EvalError::new(
                format!(
                    "{what}: `datetime` must be a datetime, got {}",
                    other.type_name()
                ),
                span,
            ))
        }
    };
    let date_base = base_date(map.get("date"), what, span)?.or(whole_base.map(|n| n.date()));
    let time_base = base_time(map.get("time"), what, span)?;
    let date = date_part_from_map(map, date_base, what, span)?;
    let clock_base = time_base
        .map(|(n, off)| n - off.unwrap_or(0) as i64 * NANOS_PER_SECOND)
        .or(whole_base.map(|n| nanos_of_day(n.time())));
    let nanos = time_part_from_map(
        map,
        clock_base.map(|n| n.rem_euclid(NANOS_PER_DAY)),
        what,
        span,
    )?;
    let offset = if local {
        None
    } else {
        timezone_from_map(map, what, span)?
    };
    let midnight = micros_of(
        date.and_hms_opt(0, 0, 0)
            .ok_or_else(|| overflow(what, span))?,
    );
    midnight
        .checked_add(nanos / 1_000)
        .and_then(|m| m.checked_sub(offset.unwrap_or(0) as i64 * 1_000_000))
        .map(RuntimeValue::DateTime)
        .ok_or_else(|| overflow(what, span))
}

fn time_from_map(
    map: &BTreeMap<String, RuntimeValue>,
    local: bool,
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    let what = if local { "localtime()" } else { "time()" };
    let mut allowed: Vec<&str> = TIME_KEYS.to_vec();
    allowed.extend(["time", "timezone"]);
    check_keys(map, &allowed, what, span)?;
    let base = base_time(map.get("time"), what, span)?;
    if base.is_none() && !map.contains_key("hour") {
        return Err(EvalError::new(format!("{what}: `hour` is required"), span));
    }
    let nanos = time_part_from_map(map, base.map(|(n, _)| n), what, span)?;
    let offset = if local {
        None
    } else {
        Some(
            timezone_from_map(map, what, span)?
                .or(base.and_then(|(_, o)| o))
                .unwrap_or(0),
        )
    };
    Ok(RuntimeValue::Time { nanos, offset })
}

fn now_time(local: bool) -> RuntimeValue {
    let micros = now_micros();
    RuntimeValue::Time {
        nanos: micros.rem_euclid(86_400_000_000) * 1_000,
        offset: (!local).then_some(0),
    }
}

/// `date(...)` forms the base builtin does not cover: a map, a datetime, an
/// extended ISO string. `None` means "not handled here".
pub fn date_extended(
    args: &[RuntimeValue],
    span: SourceSpan,
) -> Option<Result<RuntimeValue, EvalError>> {
    if !value_functions_enabled() {
        return None;
    }
    match args {
        [RuntimeValue::Map(m)] => Some(date_from_map(&lower_keys(m), span)),
        [RuntimeValue::DateTime(m)] => Some(
            ndt_from_micros(*m)
                .map(|n| RuntimeValue::Date(days_of(n.date())))
                .ok_or_else(|| overflow("date()", span)),
        ),
        [RuntimeValue::String(s)] => Some(
            match parse_date_str(s).or_else(|| {
                parse_datetime_str(s)
                    .and_then(ndt_from_micros)
                    .map(|n| n.date())
            }) {
                Some(d) => Ok(RuntimeValue::Date(days_of(d))),
                None => Err(EvalError::new(
                    format!("date(): could not parse `{s}` as an ISO-8601 date"),
                    span,
                )),
            },
        ),
        _ => None,
    }
}

/// `datetime(...)` / `localdatetime(...)` forms the base builtin does not
/// cover: a map, a date, an extended ISO string (fractional seconds, short
/// clock, compact or week dates).
pub fn datetime_extended(
    name: &str,
    args: &[RuntimeValue],
    span: SourceSpan,
) -> Option<Result<RuntimeValue, EvalError>> {
    if !value_functions_enabled() {
        return None;
    }
    let local = name == "localdatetime";
    match args {
        [RuntimeValue::Map(m)] => Some(datetime_from_map(&lower_keys(m), local, span)),
        [RuntimeValue::Date(d)] => Some(
            date_from_days(*d)
                .and_then(|d| d.and_hms_opt(0, 0, 0))
                .map(|n| RuntimeValue::DateTime(micros_of(n)))
                .ok_or_else(|| overflow(name, span)),
        ),
        [RuntimeValue::String(s)] => Some(
            parse_datetime_str(s)
                .map(RuntimeValue::DateTime)
                .ok_or_else(|| {
                    EvalError::new(
                        format!("{name}(): could not parse `{s}` as an ISO-8601 datetime"),
                        span,
                    )
                }),
        ),
        _ => None,
    }
}

// ───────────────────────────── functions ─────────────────────────────

/// Temporal functions added in 3.6. `None` means "not a function of this
/// module" so the caller keeps its unknown-function error.
pub fn call_function(
    name: &str,
    args: &[RuntimeValue],
    span: SourceSpan,
) -> Option<Result<RuntimeValue, EvalError>> {
    if !value_functions_enabled() {
        return None;
    }
    let result = match name {
        "duration" => match args {
            [RuntimeValue::Null] => Ok(RuntimeValue::Null),
            [RuntimeValue::Duration(d)] => Ok(RuntimeValue::Duration(d.clone())),
            [RuntimeValue::String(s)] => parse_iso_duration(s)
                .map(|d| RuntimeValue::Duration(Box::new(d)))
                .ok_or_else(|| {
                    EvalError::new(
                        format!("duration(): could not parse `{s}` as an ISO-8601 duration"),
                        span,
                    )
                }),
            [RuntimeValue::Map(m)] => duration_from_map(m, span),
            _ => Err(EvalError::new(
                "duration() takes an ISO-8601 string or a map of components",
                span,
            )),
        },
        "duration.between" | "duration.inmonths" | "duration.indays" | "duration.inseconds" => {
            match args {
                [RuntimeValue::Null, _] | [_, RuntimeValue::Null] => Ok(RuntimeValue::Null),
                [from, to] => duration_between(name, from, to, span),
                _ => Err(EvalError::new(
                    format!("{name}() takes two temporal values"),
                    span,
                )),
            }
        }
        "time"
        | "localtime"
        | "time.statement"
        | "time.transaction"
        | "time.realtime"
        | "localtime.statement"
        | "localtime.transaction"
        | "localtime.realtime" => {
            let local = name.starts_with("localtime");
            match args {
                [] => Ok(now_time(local)),
                [RuntimeValue::Null] => Ok(RuntimeValue::Null),
                [RuntimeValue::Time { nanos, offset }] => Ok(RuntimeValue::Time {
                    nanos: *nanos,
                    offset: if local {
                        None
                    } else {
                        Some(offset.unwrap_or(0))
                    },
                }),
                [RuntimeValue::DateTime(m)] => ndt_from_micros(*m)
                    .map(|n| RuntimeValue::Time {
                        nanos: nanos_of_day(n.time()),
                        offset: (!local).then_some(0),
                    })
                    .ok_or_else(|| overflow(name, span)),
                [RuntimeValue::String(s)] => match parse_time_str(s) {
                    Some((nanos, offset)) => Ok(RuntimeValue::Time {
                        nanos,
                        offset: if local {
                            None
                        } else {
                            Some(offset.unwrap_or(0))
                        },
                    }),
                    None => Err(EvalError::new(
                        format!("{name}(): could not parse `{s}` as an ISO-8601 time"),
                        span,
                    )),
                },
                [RuntimeValue::Map(m)] => time_from_map(&lower_keys(m), local, span),
                _ => Err(EvalError::new(
                    format!("{name}() takes no arguments, a string or a map"),
                    span,
                )),
            }
        }
        "date.statement" | "date.transaction" | "date.realtime" => match args {
            [] => Ok(RuntimeValue::Date(
                (now_micros().div_euclid(86_400_000_000)) as i32,
            )),
            _ => Err(EvalError::new(format!("{name}() takes no arguments"), span)),
        },
        "datetime.statement"
        | "datetime.transaction"
        | "datetime.realtime"
        | "localdatetime.statement"
        | "localdatetime.transaction"
        | "localdatetime.realtime" => match args {
            [] => Ok(RuntimeValue::DateTime(now_micros())),
            _ => Err(EvalError::new(format!("{name}() takes no arguments"), span)),
        },
        "datetime.fromepoch" => match args {
            [RuntimeValue::Null, _] | [_, RuntimeValue::Null] => Ok(RuntimeValue::Null),
            [RuntimeValue::Integer(s), RuntimeValue::Integer(n)] => s
                .checked_mul(1_000_000)
                .and_then(|m| m.checked_add(n / 1_000))
                .map(RuntimeValue::DateTime)
                .ok_or_else(|| overflow(name, span)),
            _ => Err(EvalError::new(
                "datetime.fromepoch(seconds, nanoseconds) expects integers",
                span,
            )),
        },
        "datetime.fromepochmillis" => match args {
            [RuntimeValue::Null] => Ok(RuntimeValue::Null),
            [RuntimeValue::Integer(ms)] => ms
                .checked_mul(1_000)
                .map(RuntimeValue::DateTime)
                .ok_or_else(|| overflow(name, span)),
            _ => Err(EvalError::new(
                "datetime.fromepochmillis(milliseconds) expects an integer",
                span,
            )),
        },
        "date.truncate" | "datetime.truncate" | "localdatetime.truncate" => {
            truncate(name, args, span)
        }
        _ => return None,
    };
    Some(result)
}

/// Operand of `duration.between`: a date-bearing value as a naive UTC
/// date-time, or a time of day.
enum Instant {
    Dated(NaiveDateTime),
    Clock(i64),
}

fn as_instant(v: &RuntimeValue) -> Option<Instant> {
    match v {
        RuntimeValue::Date(d) => date_from_days(*d)
            .and_then(|d| d.and_hms_opt(0, 0, 0))
            .map(Instant::Dated),
        RuntimeValue::DateTime(m) => ndt_from_micros(*m).map(Instant::Dated),
        RuntimeValue::Time { nanos, offset } => Some(Instant::Clock(
            nanos - offset.unwrap_or(0) as i64 * NANOS_PER_SECOND,
        )),
        _ => None,
    }
}

/// Java's `LocalDate.until(end, MONTHS)`: whole months, truncated towards zero.
fn date_months_until(a: NaiveDate, b: NaiveDate) -> i64 {
    let packed = |d: NaiveDate| (d.year() as i64 * 12 + d.month0() as i64) * 32 + d.day() as i64;
    (packed(b) - packed(a)) / 32
}

/// Java's `LocalDateTime.until` end-date adjustment for date units: a partial
/// last day does not count.
fn adjusted_end_date(a: NaiveDateTime, b: NaiveDateTime) -> NaiveDate {
    let end = b.date();
    if end > a.date() && b.time() < a.time() {
        end.pred_opt().unwrap_or(end)
    } else if end < a.date() && b.time() > a.time() {
        end.succ_opt().unwrap_or(end)
    } else {
        end
    }
}

fn add_months_ndt(t: NaiveDateTime, months: i64) -> Option<NaiveDateTime> {
    let m = Months::new(u32::try_from(months.unsigned_abs()).ok()?);
    if months >= 0 {
        t.checked_add_months(m)
    } else {
        t.checked_sub_months(m)
    }
}

fn add_months_date(t: NaiveDate, months: i64) -> Option<NaiveDate> {
    let m = Months::new(u32::try_from(months.unsigned_abs()).ok()?);
    if months >= 0 {
        t.checked_add_months(m)
    } else {
        t.checked_sub_months(m)
    }
}

fn add_days_ndt(t: NaiveDateTime, days: i64) -> Option<NaiveDateTime> {
    t.checked_add_signed(chrono::TimeDelta::try_days(days)?)
}

fn nanos_between(a: NaiveDateTime, b: NaiveDateTime) -> i128 {
    let delta = b.signed_duration_since(a);
    delta.num_seconds() as i128 * NANOS_PER_SECOND as i128 + delta.subsec_nanos() as i128
}

fn duration_between(
    name: &str,
    from: &RuntimeValue,
    to: &RuntimeValue,
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    let (Some(a), Some(b)) = (as_instant(from), as_instant(to)) else {
        return Err(EvalError::new(
            format!(
                "{name}() expects two temporal values, got {} and {}",
                from.type_name(),
                to.type_name()
            ),
            span,
        ));
    };
    let fail = || overflow(name, span);
    let d = match (a, b) {
        (Instant::Dated(a), Instant::Dated(b)) => match name {
            "duration.inmonths" => {
                let months = date_months_until(a.date(), adjusted_end_date(a, b));
                CypherDuration {
                    months,
                    ..Default::default()
                }
            }
            "duration.indays" => {
                let days = (adjusted_end_date(a, b) - a.date()).num_days();
                CypherDuration {
                    days,
                    ..Default::default()
                }
            }
            "duration.inseconds" => {
                CypherDuration::from_total_nanos(0, 0, nanos_between(a, b)).ok_or_else(fail)?
            }
            _ => {
                let months = date_months_until(a.date(), adjusted_end_date(a, b));
                let mid = add_months_ndt(a, months).ok_or_else(fail)?;
                let days = (adjusted_end_date(mid, b) - mid.date()).num_days();
                let mid = add_days_ndt(mid, days).ok_or_else(fail)?;
                CypherDuration::from_total_nanos(months, days, nanos_between(mid, b))
                    .ok_or_else(fail)?
            }
        },
        // Two times of day: only the clock difference (Neo4j: no date part).
        (Instant::Clock(a), Instant::Clock(b)) => match name {
            "duration.inmonths" | "duration.indays" => CypherDuration::default(),
            _ => CypherDuration::from_total_nanos(0, 0, (b - a) as i128).ok_or_else(fail)?,
        },
        // A time against a dated value: compare the clocks only.
        (Instant::Clock(a), Instant::Dated(b)) => match name {
            "duration.inmonths" | "duration.indays" => CypherDuration::default(),
            _ => CypherDuration::from_total_nanos(0, 0, (nanos_of_day(b.time()) - a) as i128)
                .ok_or_else(fail)?,
        },
        (Instant::Dated(a), Instant::Clock(b)) => match name {
            "duration.inmonths" | "duration.indays" => CypherDuration::default(),
            _ => CypherDuration::from_total_nanos(0, 0, (b - nanos_of_day(a.time())) as i128)
                .ok_or_else(fail)?,
        },
    };
    Ok(RuntimeValue::Duration(Box::new(d)))
}

fn truncate(
    name: &str,
    args: &[RuntimeValue],
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    let (unit, value) = match args {
        [_, RuntimeValue::Null] | [_, RuntimeValue::Null, _] => return Ok(RuntimeValue::Null),
        [RuntimeValue::String(u), v] => (u, v),
        [RuntimeValue::String(u), v, RuntimeValue::Map(m)] if m.is_empty() => (u, v),
        _ => {
            return Err(EvalError::new(
                format!("{name}(unit, value) expects a unit string and a temporal value"),
                span,
            ))
        }
    };
    let ndt = match value {
        RuntimeValue::Date(d) => date_from_days(*d).and_then(|d| d.and_hms_opt(0, 0, 0)),
        RuntimeValue::DateTime(m) => ndt_from_micros(*m),
        other => {
            return Err(EvalError::new(
                format!("{name}() cannot truncate {}", other.type_name()),
                span,
            ))
        }
    }
    .ok_or_else(|| overflow(name, span))?;
    let date = ndt.date();
    let ymd = |y: i32, m: u32, d: u32| NaiveDate::from_ymd_opt(y, m, d);
    let unit_lc = unit.to_ascii_lowercase();
    let floor_div = |y: i32, k: i32| y.div_euclid(k) * k;
    let (new_date, clock): (Option<NaiveDate>, i64) = match unit_lc.as_str() {
        "millennium" => (ymd(floor_div(date.year(), 1000), 1, 1), 0),
        "century" => (ymd(floor_div(date.year(), 100), 1, 1), 0),
        "decade" => (ymd(floor_div(date.year(), 10), 1, 1), 0),
        "year" => (ymd(date.year(), 1, 1), 0),
        "weekyear" => (
            NaiveDate::from_isoywd_opt(date.iso_week().year(), 1, chrono::Weekday::Mon),
            0,
        ),
        "quarter" => (ymd(date.year(), (date.month0() / 3) * 3 + 1, 1), 0),
        "month" => (ymd(date.year(), date.month(), 1), 0),
        "week" => (
            date.checked_sub_days(chrono::Days::new(
                date.weekday().num_days_from_monday() as u64
            )),
            0,
        ),
        "day" => (Some(date), 0),
        "hour" | "minute" | "second" | "millisecond" | "microsecond" if name != "date.truncate" => {
            let n = nanos_of_day(ndt.time());
            let step = match unit_lc.as_str() {
                "hour" => 3_600 * NANOS_PER_SECOND,
                "minute" => 60 * NANOS_PER_SECOND,
                "second" => NANOS_PER_SECOND,
                "millisecond" => 1_000_000,
                _ => 1_000,
            };
            (Some(date), n - n % step)
        }
        _ => {
            return Err(EvalError::new(
                format!("{name}(): unsupported truncation unit `{unit}`"),
                span,
            ))
        }
    };
    let new_date = new_date.ok_or_else(|| overflow(name, span))?;
    if name == "date.truncate" {
        return Ok(RuntimeValue::Date(days_of(new_date)));
    }
    let midnight = micros_of(
        new_date
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| overflow(name, span))?,
    );
    Ok(RuntimeValue::DateTime(midnight + clock / 1_000))
}

// ───────────────────────────── accessors ─────────────────────────────

fn date_component(d: NaiveDate, key: &str) -> Option<RuntimeValue> {
    let int = |v: i64| Some(RuntimeValue::Integer(v));
    match key {
        "year" => int(d.year() as i64),
        "quarter" => int(d.month0() as i64 / 3 + 1),
        "month" => int(d.month() as i64),
        "week" => int(d.iso_week().week() as i64),
        "weekyear" => int(d.iso_week().year() as i64),
        "day" => int(d.day() as i64),
        "ordinalday" => int(d.ordinal() as i64),
        "dayofweek" | "weekday" => int(d.weekday().number_from_monday() as i64),
        "dayofquarter" => {
            let start = NaiveDate::from_ymd_opt(d.year(), (d.month0() / 3) * 3 + 1, 1)?;
            int((d - start).num_days() + 1)
        }
        _ => None,
    }
}

fn clock_component(nanos: i64, key: &str) -> Option<RuntimeValue> {
    let secs = nanos / NANOS_PER_SECOND;
    let sub = nanos % NANOS_PER_SECOND;
    let int = |v: i64| Some(RuntimeValue::Integer(v));
    match key {
        "hour" => int(secs / 3600),
        "minute" => int((secs / 60) % 60),
        "second" => int(secs % 60),
        "millisecond" => int(sub / 1_000_000),
        "microsecond" => int(sub / 1_000),
        "nanosecond" => int(sub),
        _ => None,
    }
}

fn offset_component(offset: i32, key: &str) -> Option<RuntimeValue> {
    match key {
        "timezone" | "offset" => Some(RuntimeValue::String(offset_to_string(offset))),
        "offsetminutes" => Some(RuntimeValue::Integer(offset as i64 / 60)),
        "offsetseconds" => Some(RuntimeValue::Integer(offset as i64)),
        _ => None,
    }
}

/// `value.key` on a temporal value; `None` when `v` is not temporal (or the
/// knob is off) so the caller keeps its own handling. An unknown key on a
/// temporal value is NULL.
pub fn property(v: &RuntimeValue, key: &str) -> Option<RuntimeValue> {
    if !value_functions_enabled() {
        return None;
    }
    let k = key.to_ascii_lowercase();
    let k = k.as_str();
    let out = match v {
        RuntimeValue::Date(days) => date_from_days(*days).and_then(|d| date_component(d, k)),
        RuntimeValue::DateTime(micros) => match k {
            "epochseconds" => Some(RuntimeValue::Integer(micros.div_euclid(1_000_000))),
            "epochmillis" => Some(RuntimeValue::Integer(micros.div_euclid(1_000))),
            _ => ndt_from_micros(*micros).and_then(|n| {
                date_component(n.date(), k)
                    .or_else(|| clock_component(nanos_of_day(n.time()), k))
                    .or_else(|| offset_component(0, k))
            }),
        },
        RuntimeValue::Time { nanos, offset } => {
            clock_component(*nanos, k).or_else(|| offset.and_then(|o| offset_component(o, k)))
        }
        RuntimeValue::Duration(d) => d.accessor(k),
        _ => return None,
    };
    Some(out.unwrap_or(RuntimeValue::Null))
}

// ───────────────────────────── arithmetic / comparison ─────────────────────

fn add_to_date(days: i32, d: &CypherDuration) -> Option<RuntimeValue> {
    let mut date = date_from_days(days)?;
    if d.months != 0 {
        date = add_months_date(date, d.months)?;
    }
    // Neo4j: a date ignores the sub-day part of the seconds component.
    let whole_days = d.days.checked_add(d.seconds / SECONDS_PER_DAY)?;
    if whole_days != 0 {
        date = date.checked_add_signed(chrono::TimeDelta::try_days(whole_days)?)?;
    }
    Some(RuntimeValue::Date(days_of(date)))
}

fn add_to_datetime(micros: i64, d: &CypherDuration) -> Option<RuntimeValue> {
    let mut t = ndt_from_micros(micros)?;
    if d.months != 0 {
        t = add_months_ndt(t, d.months)?;
    }
    if d.days != 0 {
        t = add_days_ndt(t, d.days)?;
    }
    let base = micros_of(t);
    let delta = i64::try_from(d.total_nanos() / 1_000).ok()?;
    base.checked_add(delta).map(RuntimeValue::DateTime)
}

fn add_to_time(nanos: i64, offset: Option<i32>, d: &CypherDuration) -> RuntimeValue {
    let delta = d.total_nanos().rem_euclid(NANOS_PER_DAY as i128) as i64;
    RuntimeValue::Time {
        nanos: (nanos + delta).rem_euclid(NANOS_PER_DAY),
        offset,
    }
}

fn add_duration(v: &RuntimeValue, d: &CypherDuration) -> Option<Option<RuntimeValue>> {
    Some(match v {
        RuntimeValue::Date(days) => add_to_date(*days, d),
        RuntimeValue::DateTime(m) => add_to_datetime(*m, d),
        RuntimeValue::Time { nanos, offset } => Some(add_to_time(*nanos, *offset, d)),
        RuntimeValue::Duration(other) => other
            .checked_add(d)
            .map(|r| RuntimeValue::Duration(Box::new(r))),
        _ => return None,
    })
}

fn as_f64(v: &RuntimeValue) -> Option<f64> {
    match v {
        RuntimeValue::Integer(n) => Some(*n as f64),
        RuntimeValue::Float(f) => Some(*f),
        _ => None,
    }
}

/// `+ - * /` with a DURATION operand. `None` when neither side is a duration
/// (or the knob is off): the caller's numeric/string arithmetic applies.
/// NULL operands are handled by the caller.
pub fn binary(
    op: BinaryOp,
    a: &RuntimeValue,
    b: &RuntimeValue,
    span: SourceSpan,
) -> Option<Result<RuntimeValue, EvalError>> {
    if !value_functions_enabled() {
        return None;
    }
    if !matches!(a, RuntimeValue::Duration(_)) && !matches!(b, RuntimeValue::Duration(_)) {
        return None;
    }
    let range = || overflow("temporal arithmetic", span);
    let result = match (op, a, b) {
        (BinaryOp::Add, RuntimeValue::Duration(d), other)
        | (BinaryOp::Add, other, RuntimeValue::Duration(d)) => {
            add_duration(other, d)?.ok_or_else(range)
        }
        (BinaryOp::Sub, other, RuntimeValue::Duration(d)) => {
            let neg = match d.negate() {
                Some(n) => n,
                None => return Some(Err(range())),
            };
            add_duration(other, &neg)?.ok_or_else(range)
        }
        (BinaryOp::Mul, RuntimeValue::Duration(d), n)
        | (BinaryOp::Mul, n, RuntimeValue::Duration(d)) => match n {
            RuntimeValue::Integer(k) => d
                .scale_int(*k)
                .map(|r| RuntimeValue::Duration(Box::new(r)))
                .ok_or_else(range),
            RuntimeValue::Float(f) => d
                .scale_f64(*f)
                .map(|r| RuntimeValue::Duration(Box::new(r)))
                .ok_or_else(range),
            _ => return None,
        },
        (BinaryOp::Div, RuntimeValue::Duration(d), n) => match as_f64(n) {
            Some(0.0) => Err(EvalError::new("division of a duration by zero", span)),
            Some(x) => d
                .scale_f64(1.0 / x)
                .map(|r| RuntimeValue::Duration(Box::new(r)))
                .ok_or_else(range),
            None => return None,
        },
        _ => return None,
    };
    Some(result)
}

/// Unary minus on a duration.
pub fn negate(v: &RuntimeValue) -> Option<RuntimeValue> {
    match v {
        RuntimeValue::Duration(d) if value_functions_enabled() => Some(
            d.negate()
                .map(|n| RuntimeValue::Duration(Box::new(n)))
                .unwrap_or(RuntimeValue::Null),
        ),
        _ => None,
    }
}

/// Instant of a TIME on a common UTC clock (LOCALTIME compares as is).
fn time_key(nanos: i64, offset: Option<i32>) -> (bool, i64) {
    (
        offset.is_some(),
        nanos - offset.unwrap_or(0) as i64 * NANOS_PER_SECOND,
    )
}

/// Equality for the 3.6 value kinds; `None` when neither side is one.
pub fn equals(a: &RuntimeValue, b: &RuntimeValue) -> Option<bool> {
    match (a, b) {
        (RuntimeValue::Duration(x), RuntimeValue::Duration(y)) => Some(x == y),
        (
            RuntimeValue::Time {
                nanos: n1,
                offset: o1,
            },
            RuntimeValue::Time {
                nanos: n2,
                offset: o2,
            },
        ) => Some(time_key(*n1, *o1) == time_key(*n2, *o2)),
        (RuntimeValue::Point(x), RuntimeValue::Point(y)) => Some(x == y),
        _ => None,
    }
}

/// Ordering for TIME values (durations and points are not ordered, as in
/// Neo4j 5). `None` when not comparable.
pub fn compare(a: &RuntimeValue, b: &RuntimeValue) -> Option<std::cmp::Ordering> {
    match (a, b) {
        (
            RuntimeValue::Time {
                nanos: n1,
                offset: o1,
            },
            RuntimeValue::Time {
                nanos: n2,
                offset: o2,
            },
        ) => {
            let (k1, k2) = (time_key(*n1, *o1), time_key(*n2, *o2));
            (k1.0 == k2.0).then(|| k1.1.cmp(&k2.1))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_duration_round_trips() {
        for (text, iso) in [
            ("P1Y2M3DT4H5M6S", "P1Y2M3DT4H5M6S"),
            ("PT1.5S", "PT1.5S"),
            ("P14M", "P1Y2M"),
            ("PT0S", "PT0S"),
            ("P2W", "P14D"),
            ("-P1D", "P-1D"),
            ("PT-0.5S", "PT-0.5S"),
            ("P0.75M", "P22DT19H51M49.5S"),
            ("PT90M", "PT1H30M"),
        ] {
            let d = parse_iso_duration(text).unwrap_or_else(|| panic!("parse {text}"));
            assert_eq!(d.to_iso(), iso, "{text}");
        }
        for bad in ["", "P", "PT", "1D", "P1H", "PT1D", "P1DT"] {
            assert!(parse_iso_duration(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn date_string_forms() {
        let d = |s: &str| parse_date_str(s).map(|d| d.to_string());
        assert_eq!(d("2015-07-21").as_deref(), Some("2015-07-21"));
        assert_eq!(d("20150721").as_deref(), Some("2015-07-21"));
        assert_eq!(d("2015-07").as_deref(), Some("2015-07-01"));
        assert_eq!(d("2015").as_deref(), Some("2015-01-01"));
        assert_eq!(d("2015-W30-2").as_deref(), Some("2015-07-21"));
        assert_eq!(d("2015-202").as_deref(), Some("2015-07-21"));
        assert_eq!(d("2015-Q3-21").as_deref(), Some("2015-07-21"));
        assert!(d("2015-13-01").is_none());
        assert!(d("222\u{e9}").is_none());
        assert!(d("2015-\u{e9}").is_none());
    }
}

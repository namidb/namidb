//! Table-driven checks for the Cypher value functions: temporal
//! constructors (map / string / conversion forms), DURATION (ISO and map
//! forms, `duration.between` / `inMonths` / `inDays` / `inSeconds`,
//! arithmetic, component accessors), TIME / LOCALTIME, POINT with
//! `point.distance` / `point.withinBBox`, and the numeric function set.
//! Neo4j 5 semantics are the reference. Also: values written as properties
//! read back in their storable forms.

use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

use namidb_query::exec::temporal;
use namidb_query::{execute, execute_write, lower, parse, Params, RuntimeValue};

async fn writer(name: &str) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    WriterSession::open(store, paths).await.unwrap()
}

/// Canonical text for a value, the way a client would read it.
fn show(v: &RuntimeValue) -> String {
    match v {
        RuntimeValue::Null => "null".into(),
        RuntimeValue::Bool(b) => b.to_string(),
        RuntimeValue::Integer(n) => n.to_string(),
        RuntimeValue::Float(f) => format!("{f:?}"),
        RuntimeValue::String(s) => s.clone(),
        RuntimeValue::DateTime(m) => temporal::datetime_to_iso(*m).unwrap(),
        RuntimeValue::Point(p) => p.to_cypher_string(),
        RuntimeValue::List(items) => format!(
            "[{}]",
            items.iter().map(show).collect::<Vec<_>>().join(", ")
        ),
        other => temporal::render_iso(other).unwrap_or_else(|| format!("{other:?}")),
    }
}

async fn eval(w: &WriterSession, expr: &str) -> Result<RuntimeValue, String> {
    let query = format!("RETURN {expr} AS v");
    let parsed = parse(&query).map_err(|e| format!("parse: {e:?}"))?;
    let plan = lower(&parsed).map_err(|e| format!("lower: {e:?}"))?;
    let rows = execute(&plan, &w.snapshot(), &Params::new())
        .await
        .map_err(|e| format!("{e:?}"))?;
    Ok(rows[0].bindings.get("v").cloned().unwrap())
}

const CASES: &[(&str, &str)] = &[
    // --- B2: temporal constructors round-trip as ISO-8601.
    ("date('2026-11-25')", "2026-11-25"),
    ("toString(date('2026-11-25'))", "2026-11-25"),
    ("date({year: 2026, month: 11, day: 25})", "2026-11-25"),
    ("date({year: 2026, week: 48, dayOfWeek: 3})", "2026-11-25"),
    ("date({year: 2026, ordinalDay: 329})", "2026-11-25"),
    ("date({year: 2026, quarter: 4, dayOfQuarter: 56})", "2026-11-25"),
    ("date({date: date('2026-11-01'), day: 25})", "2026-11-25"),
    ("date('20261125')", "2026-11-25"),
    ("date('2026-W48-3')", "2026-11-25"),
    ("date('2026-329')", "2026-11-25"),
    ("date('2026-11')", "2026-11-01"),
    ("date(datetime('2026-11-25T23:00:00Z'))", "2026-11-25"),
    ("date(null)", "null"),
    ("datetime('2026-11-25T10:15:30Z')", "2026-11-25T10:15:30+00:00"),
    ("datetime('2026-11-25T10:15:30.123')", "2026-11-25T10:15:30.123+00:00"),
    ("datetime('2026-11-25T10:15+02:00')", "2026-11-25T08:15:00+00:00"),
    (
        "datetime({year: 2026, month: 11, day: 25, hour: 10, minute: 15, timezone: '+02:00'})",
        "2026-11-25T08:15:00+00:00",
    ),
    ("datetime({epochSeconds: 0})", "1970-01-01T00:00:00+00:00"),
    ("datetime({epochMillis: 1795601730500})", "2026-11-25T10:15:30.500+00:00"),
    ("datetime.fromepochmillis(1795601730500)", "2026-11-25T10:15:30.500+00:00"),
    ("datetime.fromepoch(1795601730, 0)", "2026-11-25T10:15:30+00:00"),
    ("datetime(date('2026-11-25'))", "2026-11-25T00:00:00+00:00"),
    ("localdatetime('2026-11-25T10:15')", "2026-11-25T10:15:00+00:00"),
    ("localdatetime({year: 2026, month: 11, day: 25, hour: 7})", "2026-11-25T07:00:00+00:00"),
    ("time('10:15:30')", "10:15:30Z"),
    ("time('10:15:30.25+01:00')", "10:15:30.25+01:00"),
    ("time({hour: 10, minute: 15, timezone: '-05:00'})", "10:15:00-05:00"),
    ("time(datetime('2026-11-25T10:15:30Z'))", "10:15:30Z"),
    ("localtime('10:15')", "10:15:00"),
    ("localtime({hour: 23, minute: 59, second: 59, millisecond: 1})", "23:59:59.001"),
    ("toString(time('10:15'))", "10:15:00Z"),
    // --- accessors
    ("date('2026-11-25').year", "2026"),
    ("date('2026-11-25').month", "11"),
    ("date('2026-11-25').day", "25"),
    ("date('2026-11-25').quarter", "4"),
    ("date('2026-11-25').week", "48"),
    ("date('2026-11-25').weekYear", "2026"),
    ("date('2026-11-25').dayOfWeek", "3"),
    ("date('2026-11-25').ordinalDay", "329"),
    ("date('2026-11-25').dayOfQuarter", "56"),
    ("datetime('2026-11-25T10:15:30.5Z').hour", "10"),
    ("datetime('2026-11-25T10:15:30.5Z').minute", "15"),
    ("datetime('2026-11-25T10:15:30.5Z').second", "30"),
    ("datetime('2026-11-25T10:15:30.5Z').millisecond", "500"),
    ("datetime('2026-11-25T10:15:30.5Z').epochSeconds", "1795601730"),
    ("datetime('2026-11-25T10:15:30.5Z').epochMillis", "1795601730500"),
    ("datetime('2026-11-25T10:15:30.5Z').timezone", "Z"),
    ("time('10:15:30.25+01:00').hour", "10"),
    ("time('10:15:30.25+01:00').millisecond", "250"),
    ("time('10:15:30.25+01:00').offsetMinutes", "60"),
    ("time('10:15:30.25+01:00').offset", "+01:00"),
    // --- F5: duration constructors
    ("duration('P1Y2M10DT12H45M30.25S')", "P1Y2M10DT12H45M30.25S"),
    ("toString(duration('P14M'))", "P1Y2M"),
    ("duration('P2W')", "P14D"),
    ("duration('PT90M')", "PT1H30M"),
    ("duration('-P1D')", "P-1D"),
    ("duration('PT0S')", "PT0S"),
    ("duration({days: 14, hours: 16, minutes: 12})", "P14DT16H12M"),
    ("duration({months: 5, days: 1.5})", "P5M1DT12H"),
    ("duration({months: 0.75})", "P22DT19H51M49.5S"),
    ("duration({weeks: 2.5})", "P17DT12H"),
    (
        "duration({minutes: 1.5, seconds: 1, milliseconds: 123, microseconds: 456, nanoseconds: 789})",
        "PT1M31.123456789S",
    ),
    ("duration(null)", "null"),
    // duration.between & co (Neo4j documentation examples)
    ("duration.between(date('1984-10-11'), date('2015-06-24'))", "P30Y8M13D"),
    (
        "duration.between(localdatetime('2015-07-21T21:40:32.142'), localdatetime('2016-07-21T21:45:22.142'))",
        "P1YT4M50S",
    ),
    (
        "duration.between(datetime('2017-10-28T23:00+02:00'), datetime('2017-10-29T04:00+01:00'))",
        "PT6H",
    ),
    ("duration.between(date('2020-01-31'), date('2020-02-29'))", "P29D"),
    ("duration.between(date('2015-06-24'), date('1984-10-11'))", "P-30Y-8M-13D"),
    ("duration.between(time('10:00'), time('12:30'))", "PT2H30M"),
    ("duration.inDays(date('2014-10-11'), date('2015-08-06'))", "P299D"),
    ("duration.inMonths(date('2014-10-11'), date('2015-08-06'))", "P9M"),
    ("duration.inSeconds(date('2014-10-11'), date('2014-10-12'))", "PT24H"),
    ("duration.inDays(date('2014-10-11'), date('2015-08-06')).days", "299"),
    ("duration.between(date('2026-01-01'), null)", "null"),
    // duration accessors (Neo4j documentation example)
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).years", "1"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).quarters", "5"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).months", "16"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).weeks", "15"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).days", "111"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).hours", "1"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).minutes", "61"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).seconds", "3661"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).milliseconds", "3661111"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).nanoseconds", "3661111111111"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).quartersOfYear", "1"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).monthsOfQuarter", "1"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).monthsOfYear", "4"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).daysOfWeek", "6"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).minutesOfHour", "1"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).secondsOfMinute", "1"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).millisecondsOfSecond", "111"),
    ("duration({years: 1, months: 4, days: 111, hours: 1, minutes: 1, seconds: 1, nanoseconds: 111111111}).nanosecondsOfSecond", "111111111"),
    // temporal arithmetic
    ("date('2026-01-31') + duration('P1M')", "2026-02-28"),
    ("date('2026-11-25') + duration({days: 10})", "2026-12-05"),
    ("duration({days: 10}) + date('2026-11-25')", "2026-12-05"),
    ("date('2026-03-01') - duration('P1D')", "2026-02-28"),
    ("date('2026-01-01') + duration('PT36H')", "2026-01-02"),
    ("datetime('2026-01-01T10:00:00Z') + duration('PT90M')", "2026-01-01T11:30:00+00:00"),
    ("datetime('2026-01-01T10:00:00Z') - duration({days: 1, hours: 2})", "2025-12-31T08:00:00+00:00"),
    ("datetime('2026-01-31T10:00:00Z') + duration('P1M')", "2026-02-28T10:00:00+00:00"),
    ("time('10:00') + duration('PT15H')", "01:00:00Z"),
    ("duration('P1D') + duration('PT2H')", "P1DT2H"),
    ("duration('P1D') - duration('PT2H')", "P1DT-2H"),
    ("duration('P1M') * 2", "P2M"),
    ("2 * duration('PT1H')", "PT2H"),
    ("duration('PT1H') / 2", "PT30M"),
    ("duration('P1M') / 2", "P15DT5H14M33S"),
    ("-duration('P1D')", "P-1D"),
    ("date('2026-01-01') + duration.between(date('2026-01-01'), date('2026-03-15'))", "2026-03-15"),
    ("'took ' + duration('PT5M')", "took PT5M"),
    // comparisons
    ("duration('P1D') = duration({days: 1})", "true"),
    ("duration('P1D') = duration('PT24H')", "false"),
    ("time('10:00+01:00') = time('09:00Z')", "true"),
    ("time('10:00Z') < time('11:00Z')", "true"),
    ("date.truncate('month', date('2026-11-25'))", "2026-11-01"),
    ("date.truncate('week', date('2026-11-25'))", "2026-11-23"),
    ("date.truncate('quarter', date('2026-11-25'))", "2026-10-01"),
    ("datetime.truncate('hour', datetime('2026-11-25T10:15:30Z'))", "2026-11-25T10:00:00+00:00"),
    // --- F5: points
    ("point({x: 3, y: 4})", "point({x: 3.0, y: 4.0, crs: 'cartesian'})"),
    ("point({x: 3, y: 4}).srid", "7203"),
    ("point({x: 3, y: 4, z: 1}).crs", "cartesian-3d"),
    ("point({latitude: 56.7, longitude: 12.78}).srid", "4326"),
    ("point({latitude: 56.7, longitude: 12.78}).latitude", "56.7"),
    ("point({latitude: 56.7, longitude: 12.78}).longitude", "12.78"),
    ("point({latitude: 56.7, longitude: 12.78, height: 100}).crs", "wgs-84-3d"),
    ("point({x: 12.78, y: 56.7, crs: 'wgs-84'}).latitude", "56.7"),
    ("point({x: 1, y: 2, srid: 7203}).x", "1.0"),
    ("point.distance(point({x: 0, y: 0}), point({x: 3, y: 4}))", "5.0"),
    ("distance(point({x: 0, y: 0}), point({x: 3, y: 4}))", "5.0"),
    ("point.distance(point({x: 0, y: 0, z: 0}), point({x: 1, y: 2, z: 2}))", "3.0"),
    ("point.distance(point({x: 0, y: 0}), point({latitude: 0, longitude: 0}))", "null"),
    ("point.distance(point({x: 0, y: 0}), null)", "null"),
    ("point.withinBBox(point({x: 1, y: 1}), point({x: 0, y: 0}), point({x: 2, y: 2}))", "true"),
    ("point.withinBBox(point({x: 3, y: 1}), point({x: 0, y: 0}), point({x: 2, y: 2}))", "false"),
    (
        "point.withinBBox(point({longitude: 179.5, latitude: 0}), point({longitude: 179, latitude: -1}), point({longitude: -179, latitude: 1}))",
        "true",
    ),
    ("point({x: null, y: 1})", "null"),
    ("point({x: 1, y: 2}) = point({x: 1.0, y: 2.0})", "true"),
    ("point({x: 1, y: 2}) = point({x: 1, y: 3})", "false"),
    // --- F5: numeric functions
    ("log(e())", "1.0"),
    ("log10(1000)", "3.0"),
    ("log2(8)", "3.0"),
    ("exp(0)", "1.0"),
    ("sqrt(16)", "4.0"),
    ("cbrt(27)", "3.0"),
    ("round(3.14159, 2)", "3.14"),
    ("round(1.005, 2)", "1.01"),
    ("round(2.5, 0, 'HALF_EVEN')", "2.0"),
    ("round(-1.55, 1, 'HALF_DOWN')", "-1.5"),
    ("round(3.7)", "4.0"),
    ("abs(degrees(pi()) - 180.0) < 1e-9", "true"),
    ("abs(radians(180) - pi()) < 1e-12", "true"),
    ("abs(atan2(1, 1) - pi() / 4) < 1e-12", "true"),
    ("sin(0)", "0.0"),
    ("cos(0)", "1.0"),
    ("haversin(0)", "0.0"),
    ("isNaN(0.0 / 0.0)", "true"),
    ("isNaN(1)", "false"),
    ("log(null)", "null"),
    ("rand() >= 0.0 AND rand() < 1.0", "true"),
];

#[tokio::test]
async fn value_functions_table() {
    let w = writer("value-fns-table").await;
    let mut failures = Vec::new();
    for (expr, expected) in CASES {
        match eval(&w, expr).await {
            Ok(v) => {
                let got = show(&v);
                if got != *expected {
                    failures.push(format!(
                        "{expr}\n    expected {expected}\n    got      {got}"
                    ));
                }
            }
            Err(e) => failures.push(format!("{expr}\n    error {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[tokio::test]
async fn geographic_distance_is_haversine_metres() {
    let w = writer("value-fns-geo").await;
    // One degree of longitude on the equator: R * pi / 180.
    let v = eval(
        &w,
        "point.distance(point({longitude: 0, latitude: 0}), point({longitude: 1, latitude: 0}))",
    )
    .await
    .unwrap();
    let RuntimeValue::Float(d) = v else {
        panic!("{v:?}")
    };
    assert!(
        (d - 6_378_140.0 * std::f64::consts::PI / 180.0).abs() < 1e-6,
        "{d}"
    );
    let v = eval(
        &w,
        "point.distance(point({longitude: 12.78, latitude: 56.7}), point({longitude: 12.79, latitude: 56.71}))",
    )
    .await
    .unwrap();
    let RuntimeValue::Float(d) = v else {
        panic!("{v:?}")
    };
    assert!((d - 1269.89).abs() < 0.05, "{d}");
}

#[tokio::test]
async fn invalid_inputs_are_errors_not_garbage() {
    let w = writer("value-fns-errors").await;
    for expr in [
        "duration('P1H')",
        "duration('banana')",
        "duration({lightyears: 1})",
        "date({year: 2026, month: 13})",
        "date({month: 2})",
        "date('2026-02-30')",
        "time('25:00')",
        "datetime({year: 2026, timezone: 'Mars/Base'})",
        "point({x: 1})",
        "point({latitude: 91, longitude: 0})",
        "point({x: 1, y: 2, crs: 'wgs-84-3d'})",
        "duration('P1D') / 0",
        "log('ten')",
        "round(1.5, 1, 'SIDEWAYS')",
    ] {
        assert!(eval(&w, expr).await.is_err(), "`{expr}` should fail");
    }
}

#[tokio::test]
async fn stored_values_read_back_in_their_storable_forms() {
    let mut w = writer("value-fns-store").await;
    let plan = lower(
        &parse(
            "CREATE (n:Item {d: duration('P1DT2H'), t: time('10:00+01:00'), \
             p: point({x: 1, y: 2}), day: date('2026-11-25')}) RETURN n.d AS d, n.p.srid AS srid",
        )
        .unwrap(),
    )
    .unwrap();
    let created = execute_write(&plan, &mut w, &Params::new()).await.unwrap();
    // CREATE ... RETURN shows the stored form, exactly what a later MATCH reads.
    assert_eq!(created.rows.len(), 1);
    assert_eq!(show(created.rows[0].bindings.get("d").unwrap()), "P1DT2H");
    assert_eq!(show(created.rows[0].bindings.get("srid").unwrap()), "7203");
    let query = "MATCH (n:Item) RETURN n.d AS d, n.t AS t, n.p.x AS px, \
                 date('2026-01-01') + duration(n.d) AS shifted, \
                 time(n.t).hour AS hour, \
                 point.distance(n.p, point({x: 4, y: 6})) AS dist, \
                 point.distance(point(n.p), point({x: 4, y: 6})) AS dist2, \
                 n.day.year AS year, n.day AS day";
    let plan = lower(&parse(query).unwrap()).unwrap();
    let rows = execute(&plan, &w.snapshot(), &Params::new()).await.unwrap();
    assert_eq!(rows.len(), 1);
    let get = |k: &str| show(rows[0].bindings.get(k).unwrap());
    assert_eq!(get("d"), "P1DT2H");
    assert_eq!(get("t"), "10:00:00+01:00");
    assert_eq!(get("px"), "1.0");
    assert_eq!(get("shifted"), "2026-01-02");
    assert_eq!(get("hour"), "10");
    assert_eq!(get("dist"), "5.0");
    assert_eq!(get("dist2"), "5.0");
    assert_eq!(get("year"), "2026");
    assert_eq!(get("day"), "2026-11-25");
}

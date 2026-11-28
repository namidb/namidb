//! Cypher POINT values: `point({x, y[, z]})`, `point({longitude, latitude
//! [, height]})`, `point.distance` (cartesian / WGS-84 haversine, as Neo4j
//! computes it), `point.withinBBox`, and the `.x / .y / .latitude / .crs`
//! accessors. Neo4j 5 semantics are the reference.
//!
//! Storage keeps its existing value set: a POINT written as a property is
//! stored as the map `{crs, srid, x, y[, z]}`, which `point(n.p)` turns back
//! into a point (and which `point.distance` accepts directly), so no on-disk
//! format changes.

use std::collections::BTreeMap;

use super::expr::EvalError;
use super::temporal::value_functions_enabled;
use super::value::RuntimeValue;
use crate::parser::SourceSpan;

pub const SRID_CARTESIAN: u32 = 7203;
pub const SRID_CARTESIAN_3D: u32 = 9157;
pub const SRID_WGS84: u32 = 4326;
pub const SRID_WGS84_3D: u32 = 4979;
/// Earth radius Neo4j's haversine uses (metres).
const EARTH_RADIUS_METERS: f64 = 6_378_140.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CypherPoint {
    pub srid: u32,
    pub x: f64,
    pub y: f64,
    pub z: Option<f64>,
}

impl CypherPoint {
    pub fn is_geographic(&self) -> bool {
        matches!(self.srid, SRID_WGS84 | SRID_WGS84_3D)
    }

    pub fn crs_name(&self) -> &'static str {
        match self.srid {
            SRID_WGS84 => "wgs-84",
            SRID_WGS84_3D => "wgs-84-3d",
            SRID_CARTESIAN_3D => "cartesian-3d",
            _ => "cartesian",
        }
    }

    /// The storable / JSON map form: `{crs, srid, x, y[, z]}`.
    pub fn to_map(&self) -> BTreeMap<String, RuntimeValue> {
        let mut m = BTreeMap::new();
        m.insert("crs".into(), RuntimeValue::String(self.crs_name().into()));
        m.insert("srid".into(), RuntimeValue::Integer(self.srid as i64));
        m.insert("x".into(), RuntimeValue::Float(self.x));
        m.insert("y".into(), RuntimeValue::Float(self.y));
        if let Some(z) = self.z {
            m.insert("z".into(), RuntimeValue::Float(z));
        }
        m
    }

    /// `toString(point)`: `point({x: 1.0, y: 2.0, crs: 'cartesian'})`.
    pub fn to_cypher_string(&self) -> String {
        let f = |v: f64| {
            if v.fract() == 0.0 && v.is_finite() {
                format!("{v:.1}")
            } else {
                format!("{v}")
            }
        };
        match self.z {
            Some(z) => format!(
                "point({{x: {}, y: {}, z: {}, crs: '{}'}})",
                f(self.x),
                f(self.y),
                f(z),
                self.crs_name()
            ),
            None => format!(
                "point({{x: {}, y: {}, crs: '{}'}})",
                f(self.x),
                f(self.y),
                self.crs_name()
            ),
        }
    }

    fn accessor(&self, key: &str) -> RuntimeValue {
        let geo = self.is_geographic();
        match key {
            "x" => RuntimeValue::Float(self.x),
            "y" => RuntimeValue::Float(self.y),
            "z" => self.z.map_or(RuntimeValue::Null, RuntimeValue::Float),
            "longitude" if geo => RuntimeValue::Float(self.x),
            "latitude" if geo => RuntimeValue::Float(self.y),
            "height" if geo => self.z.map_or(RuntimeValue::Null, RuntimeValue::Float),
            "crs" => RuntimeValue::String(self.crs_name().into()),
            "srid" => RuntimeValue::Integer(self.srid as i64),
            _ => RuntimeValue::Null,
        }
    }
}

fn srid_for_crs(name: &str) -> Option<u32> {
    Some(match name.to_ascii_lowercase().as_str() {
        "cartesian" => SRID_CARTESIAN,
        "cartesian-3d" => SRID_CARTESIAN_3D,
        "wgs-84" | "wgs84" => SRID_WGS84,
        "wgs-84-3d" | "wgs84-3d" => SRID_WGS84_3D,
        _ => return None,
    })
}

fn err(msg: impl Into<String>, span: SourceSpan) -> EvalError {
    EvalError::new(format!("point(): {}", msg.into()), span)
}

/// Build a point from its map form. A NULL coordinate makes the point NULL.
pub fn point_from_map(
    raw: &BTreeMap<String, RuntimeValue>,
    span: SourceSpan,
) -> Result<RuntimeValue, EvalError> {
    let map: BTreeMap<String, &RuntimeValue> = raw
        .iter()
        .map(|(k, v)| (k.to_ascii_lowercase(), v))
        .collect();
    for key in map.keys() {
        if !matches!(
            key.as_str(),
            "x" | "y" | "z" | "longitude" | "latitude" | "height" | "crs" | "srid"
        ) {
            return Err(err(format!("unknown field `{key}`"), span));
        }
    }
    let num = |key: &str| -> Result<Option<Option<f64>>, EvalError> {
        match map.get(key) {
            None => Ok(None),
            Some(RuntimeValue::Null) => Ok(Some(None)),
            Some(RuntimeValue::Integer(n)) => Ok(Some(Some(*n as f64))),
            Some(RuntimeValue::Float(f)) if f.is_finite() => Ok(Some(Some(*f))),
            Some(other) => Err(err(
                format!("`{key}` must be a finite number, got {}", other.type_name()),
                span,
            )),
        }
    };
    let (x, y, z, lon, lat, h) = (
        num("x")?,
        num("y")?,
        num("z")?,
        num("longitude")?,
        num("latitude")?,
        num("height")?,
    );
    let coords = [x, y, z, lon, lat, h];
    if coords.iter().any(|c| matches!(c, Some(None))) {
        return Ok(RuntimeValue::Null);
    }
    let flat = |c: Option<Option<f64>>| c.flatten();
    let cartesian_keys = x.is_some() || y.is_some() || z.is_some();
    let geographic_keys = lon.is_some() || lat.is_some() || h.is_some();
    if cartesian_keys && geographic_keys {
        return Err(err("mixes x/y/z with longitude/latitude/height", span));
    }
    let srid_from_crs = match map.get("crs") {
        None | Some(RuntimeValue::Null) => None,
        Some(RuntimeValue::String(s)) => {
            Some(srid_for_crs(s).ok_or_else(|| err(format!("unknown crs `{s}`"), span))?)
        }
        Some(other) => {
            return Err(err(
                format!("`crs` must be a string, got {}", other.type_name()),
                span,
            ))
        }
    };
    let srid_given = match map.get("srid") {
        None | Some(RuntimeValue::Null) => None,
        Some(RuntimeValue::Integer(n)) => Some(
            u32::try_from(*n)
                .ok()
                .filter(|s| {
                    matches!(
                        *s,
                        SRID_CARTESIAN | SRID_CARTESIAN_3D | SRID_WGS84 | SRID_WGS84_3D
                    )
                })
                .ok_or_else(|| err(format!("unsupported srid {n}"), span))?,
        ),
        Some(other) => {
            return Err(err(
                format!("`srid` must be an integer, got {}", other.type_name()),
                span,
            ))
        }
    };
    if let (Some(a), Some(b)) = (srid_from_crs, srid_given) {
        if a != b {
            return Err(err("`crs` and `srid` disagree", span));
        }
    }
    let (px, py, pz) = if geographic_keys {
        (flat(lon), flat(lat), flat(h))
    } else {
        (flat(x), flat(y), flat(z))
    };
    let (Some(px), Some(py)) = (px, py) else {
        return Err(err(
            "needs x and y, or longitude and latitude",
            span,
        ));
    };
    let srid = match srid_from_crs.or(srid_given) {
        Some(s) => s,
        None => match (geographic_keys, pz.is_some()) {
            (true, false) => SRID_WGS84,
            (true, true) => SRID_WGS84_3D,
            (false, false) => SRID_CARTESIAN,
            (false, true) => SRID_CARTESIAN_3D,
        },
    };
    let three_d = matches!(srid, SRID_CARTESIAN_3D | SRID_WGS84_3D);
    if three_d != pz.is_some() {
        return Err(err(
            "the coordinate count does not match the coordinate system",
            span,
        ));
    }
    let point = CypherPoint {
        srid,
        x: px,
        y: py,
        z: pz,
    };
    if geographic_keys && !point.is_geographic() {
        return Err(err(
            "longitude/latitude need a geographic crs (wgs-84)",
            span,
        ));
    }
    if point.is_geographic() && (!(-90.0..=90.0).contains(&py) || !(-180.0..=180.0).contains(&px))
    {
        return Err(err(
            "latitude must be within [-90, 90] and longitude within [-180, 180]",
            span,
        ));
    }
    Ok(RuntimeValue::Point(Box::new(point)))
}

/// A point operand: a POINT, or its stored map form.
fn as_point(v: &RuntimeValue, span: SourceSpan) -> Result<Option<CypherPoint>, EvalError> {
    match v {
        RuntimeValue::Null => Ok(None),
        RuntimeValue::Point(p) => Ok(Some(**p)),
        RuntimeValue::Map(m) => match point_from_map(m, span)? {
            RuntimeValue::Point(p) => Ok(Some(*p)),
            _ => Ok(None),
        },
        other => Err(EvalError::new(
            format!("expected a point, got {}", other.type_name()),
            span,
        )),
    }
}

/// Distance in the points' coordinate system: euclidean for cartesian, the
/// haversine great-circle distance in metres for WGS-84 (with the height
/// difference folded in for 3D, as Neo4j does). `None` when the systems
/// differ.
pub fn distance(a: &CypherPoint, b: &CypherPoint) -> Option<f64> {
    if a.srid != b.srid {
        return None;
    }
    if !a.is_geographic() {
        let dz = match (a.z, b.z) {
            (Some(z1), Some(z2)) => z2 - z1,
            _ => 0.0,
        };
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        return Some((dx * dx + dy * dy + dz * dz).sqrt());
    }
    let (lat1, lat2) = (a.y.to_radians(), b.y.to_radians());
    let d_lat = (b.y - a.y).to_radians();
    let d_lon = (b.x - a.x).to_radians();
    let h = (d_lat / 2.0).sin().powi(2) + lat1.cos() * lat2.cos() * (d_lon / 2.0).sin().powi(2);
    let c = 2.0 * h.sqrt().atan2((1.0 - h).sqrt());
    match (a.z, b.z) {
        (Some(h1), Some(h2)) => {
            let surface = (EARTH_RADIUS_METERS + (h1 + h2) / 2.0) * c;
            let dh = h2 - h1;
            Some((surface * surface + dh * dh).sqrt())
        }
        _ => Some(EARTH_RADIUS_METERS * c),
    }
}

fn within_bbox(p: &CypherPoint, lower: &CypherPoint, upper: &CypherPoint) -> Option<bool> {
    if p.srid != lower.srid || p.srid != upper.srid {
        return None;
    }
    if lower.y > upper.y {
        return None;
    }
    let x_in = if p.is_geographic() && lower.x > upper.x {
        // The box crosses the antimeridian.
        p.x >= lower.x || p.x <= upper.x
    } else {
        lower.x <= p.x && p.x <= upper.x
    };
    let z_in = match (p.z, lower.z, upper.z) {
        (Some(z), Some(lz), Some(uz)) => lz <= z && z <= uz,
        _ => true,
    };
    Some(x_in && lower.y <= p.y && p.y <= upper.y && z_in)
}

/// Spatial functions. `None` means "not a function of this module".
pub fn call_function(
    name: &str,
    args: &[RuntimeValue],
    span: SourceSpan,
) -> Option<Result<RuntimeValue, EvalError>> {
    if !value_functions_enabled() {
        return None;
    }
    let result = match name {
        "point" => match args {
            [RuntimeValue::Null] => Ok(RuntimeValue::Null),
            [RuntimeValue::Point(p)] => Ok(RuntimeValue::Point(p.clone())),
            [RuntimeValue::Map(m)] => point_from_map(m, span),
            _ => Err(EvalError::new("point() takes a map of coordinates", span)),
        },
        "point.distance" | "distance" => match args {
            [a, b] => (|| {
                let (Some(a), Some(b)) = (as_point(a, span)?, as_point(b, span)?) else {
                    return Ok(RuntimeValue::Null);
                };
                Ok(distance(&a, &b).map_or(RuntimeValue::Null, RuntimeValue::Float))
            })(),
            _ => Err(EvalError::new(format!("{name}() takes two points"), span)),
        },
        "point.withinbbox" => match args {
            [p, lower, upper] => (|| {
                let (Some(p), Some(lower), Some(upper)) = (
                    as_point(p, span)?,
                    as_point(lower, span)?,
                    as_point(upper, span)?,
                ) else {
                    return Ok(RuntimeValue::Null);
                };
                Ok(within_bbox(&p, &lower, &upper).map_or(RuntimeValue::Null, RuntimeValue::Bool))
            })(),
            _ => Err(EvalError::new(
                "point.withinBBox(point, lowerLeft, upperRight) takes three points",
                span,
            )),
        },
        _ => return None,
    };
    Some(result)
}

/// `p.key` on a point; `None` when `v` is not a point.
pub fn property(v: &RuntimeValue, key: &str) -> Option<RuntimeValue> {
    match v {
        RuntimeValue::Point(p) if value_functions_enabled() => {
            Some(p.accessor(key.to_ascii_lowercase().as_str()))
        }
        _ => None,
    }
}

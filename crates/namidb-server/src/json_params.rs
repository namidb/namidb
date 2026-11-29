//! 3.6 c-write (fw2 leftover): `/v0/cypher` parameters parsed without a
//! `serde_json::Value` tree for number arrays.
//!
//! An embedding parameter (`"v": [0.12, -0.5, ...]`, often thousands of
//! numbers, often many per request in an `UNWIND` batch) used to be parsed
//! into a `serde_json::Value` per number (32 bytes each, plus the array) and
//! then converted. A flat array of numbers is now read straight into a
//! `Vec<f64>` (8 bytes a number) or, when it mixes integers and floats, a
//! vector of 16-byte numbers. Every other shape keeps the tree. The
//! conversion to runtime values, its order and its 400 errors (an integer
//! beyond the 64-bit signed range, a malformed `$f32_b64` packed vector)
//! are exactly those of the tree path, which stays in use with
//! `NAMIDB_HTTP_COMPACT_PARAMS=0` (3.6.0-rc1).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use namidb_query::{Params, RuntimeValue};
use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

static COMPACT_REQUESTS: AtomicU64 = AtomicU64::new(0);

/// Parameter maps parsed the compact way.
pub(crate) fn compact_requests() -> u64 {
    COMPACT_REQUESTS.load(Ordering::Relaxed)
}

fn compact_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("NAMIDB_HTTP_COMPACT_PARAMS").map_or(true, |v| v.trim() != "0")
    })
}

/// One number as JSON spelled it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum JsonNum {
    I64(i64),
    /// A positive integer beyond `i64::MAX` (refused at conversion).
    U64(u64),
    F64(f64),
}

/// A parameter value. Objects keep `serde_json::Map`'s semantics (sorted
/// keys, the last duplicate wins).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ParamJson {
    Null,
    Bool(bool),
    Num(JsonNum),
    Str(String),
    /// A non-empty array of floats only.
    Floats(Vec<f64>),
    /// A non-empty array of numbers only, integers among them.
    Nums(Vec<JsonNum>),
    List(Vec<ParamJson>),
    Map(BTreeMap<String, ParamJson>),
}

/// The `params` object of a request.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ParamMap {
    Compact(BTreeMap<String, ParamJson>),
    /// `NAMIDB_HTTP_COMPACT_PARAMS=0`: the tree, as before.
    Legacy(serde_json::Map<String, serde_json::Value>),
}

impl Default for ParamMap {
    fn default() -> Self {
        ParamMap::Compact(BTreeMap::new())
    }
}

fn overflow(n: u64) -> String {
    // The tree path printed the `serde_json::Number`, the same digits.
    format!("integer param {n} exceeds the 64-bit signed range")
}

fn num_to_runtime(n: JsonNum) -> Result<RuntimeValue, String> {
    match n {
        JsonNum::I64(i) => Ok(RuntimeValue::Integer(i)),
        JsonNum::U64(u) => Err(overflow(u)),
        JsonNum::F64(f) => Ok(RuntimeValue::Float(f)),
    }
}

impl ParamJson {
    fn to_runtime(&self) -> Result<RuntimeValue, String> {
        Ok(match self {
            ParamJson::Null => RuntimeValue::Null,
            ParamJson::Bool(b) => RuntimeValue::Bool(*b),
            ParamJson::Num(n) => num_to_runtime(*n)?,
            ParamJson::Str(s) => RuntimeValue::String(s.clone()),
            ParamJson::Floats(values) => {
                RuntimeValue::List(values.iter().map(|f| RuntimeValue::Float(*f)).collect())
            }
            ParamJson::Nums(values) => {
                let mut out = Vec::with_capacity(values.len());
                for n in values {
                    out.push(num_to_runtime(*n)?);
                }
                RuntimeValue::List(out)
            }
            ParamJson::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(item.to_runtime()?);
                }
                RuntimeValue::List(out)
            }
            ParamJson::Map(entries) => {
                // `{"$f32_b64": "..."}`: the packed vector, decided by the
                // same function (and errors) as the tree path.
                if let Some((key, value)) = entries.iter().next() {
                    if entries.len() == 1 && key == crate::statement::PACKED_F32_KEY {
                        let mut one = serde_json::Map::new();
                        one.insert(key.clone(), value.to_json());
                        if let Some(packed) = crate::statement::packed_vector_param(&one) {
                            return packed.map(RuntimeValue::Vector);
                        }
                    }
                }
                let mut out = BTreeMap::new();
                for (key, value) in entries {
                    out.insert(key.clone(), value.to_runtime()?);
                }
                RuntimeValue::Map(out)
            }
        })
    }

    /// The equivalent JSON value.
    pub(crate) fn to_json(&self) -> serde_json::Value {
        fn num(n: JsonNum) -> serde_json::Value {
            match n {
                JsonNum::I64(i) => serde_json::Value::from(i),
                JsonNum::U64(u) => serde_json::Value::from(u),
                JsonNum::F64(f) => serde_json::Number::from_f64(f)
                    .map_or(serde_json::Value::Null, serde_json::Value::Number),
            }
        }
        match self {
            ParamJson::Null => serde_json::Value::Null,
            ParamJson::Bool(b) => serde_json::Value::Bool(*b),
            ParamJson::Num(n) => num(*n),
            ParamJson::Str(s) => serde_json::Value::String(s.clone()),
            ParamJson::Floats(values) => values
                .iter()
                .map(|f| num(JsonNum::F64(*f)))
                .collect::<Vec<_>>()
                .into(),
            ParamJson::Nums(values) => values.iter().map(|n| num(*n)).collect::<Vec<_>>().into(),
            ParamJson::List(items) => items
                .iter()
                .map(ParamJson::to_json)
                .collect::<Vec<_>>()
                .into(),
            ParamJson::Map(entries) => serde_json::Value::Object(
                entries
                    .iter()
                    .map(|(key, value)| (key.clone(), value.to_json()))
                    .collect(),
            ),
        }
    }
}

impl ParamMap {
    /// The runtime parameters; `Err` is the 400 message.
    pub(crate) fn to_runtime(&self) -> Result<Params, String> {
        match self {
            ParamMap::Legacy(map) => crate::params_from_json(map),
            ParamMap::Compact(entries) => {
                let mut params = Params::new();
                for (key, value) in entries {
                    params.insert(key.clone(), value.to_runtime()?);
                }
                Ok(params)
            }
        }
    }

    /// One parameter as JSON (tests).
    #[cfg(test)]
    pub(crate) fn get_json(&self, key: &str) -> Option<serde_json::Value> {
        match self {
            ParamMap::Legacy(map) => map.get(key).cloned(),
            ParamMap::Compact(entries) => entries.get(key).map(ParamJson::to_json),
        }
    }
}

struct ValueVisitor;

impl<'de> Visitor<'de> for ValueVisitor {
    type Value = ParamJson;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    fn visit_bool<E>(self, value: bool) -> Result<ParamJson, E> {
        Ok(ParamJson::Bool(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<ParamJson, E> {
        Ok(ParamJson::Num(JsonNum::I64(value)))
    }

    fn visit_u64<E>(self, value: u64) -> Result<ParamJson, E> {
        Ok(ParamJson::Num(match i64::try_from(value) {
            Ok(i) => JsonNum::I64(i),
            Err(_) => JsonNum::U64(value),
        }))
    }

    fn visit_f64<E>(self, value: f64) -> Result<ParamJson, E> {
        // serde_json's tree turns a non-finite float into null.
        Ok(if value.is_finite() {
            ParamJson::Num(JsonNum::F64(value))
        } else {
            ParamJson::Null
        })
    }

    fn visit_str<E>(self, value: &str) -> Result<ParamJson, E> {
        Ok(ParamJson::Str(value.to_string()))
    }

    fn visit_string<E>(self, value: String) -> Result<ParamJson, E> {
        Ok(ParamJson::Str(value))
    }

    fn visit_none<E>(self) -> Result<ParamJson, E> {
        Ok(ParamJson::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<ParamJson, D::Error> {
        Deserialize::deserialize(deserializer)
    }

    fn visit_unit<E>(self) -> Result<ParamJson, E> {
        Ok(ParamJson::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ParamJson, A::Error> {
        // Numbers go straight into a flat vector until something else shows
        // up; only then is the array a list of values.
        let hint = seq.size_hint().unwrap_or(0).min(4096);
        let mut floats: Vec<f64> = Vec::with_capacity(hint);
        let mut nums: Option<Vec<JsonNum>> = None;
        while let Some(item) = seq.next_element::<ParamJson>()? {
            match (item, &mut nums) {
                (ParamJson::Num(JsonNum::F64(f)), None) => floats.push(f),
                (ParamJson::Num(n), None) => {
                    let mut grown: Vec<JsonNum> = Vec::with_capacity(floats.capacity().max(1));
                    grown.extend(floats.drain(..).map(JsonNum::F64));
                    grown.push(n);
                    nums = Some(grown);
                }
                (ParamJson::Num(n), Some(nums)) => nums.push(n),
                (other, _) => {
                    let mut list: Vec<ParamJson> = match nums.take() {
                        Some(nums) => nums.into_iter().map(ParamJson::Num).collect(),
                        None => floats
                            .drain(..)
                            .map(|f| ParamJson::Num(JsonNum::F64(f)))
                            .collect(),
                    };
                    list.push(other);
                    while let Some(item) = seq.next_element::<ParamJson>()? {
                        list.push(item);
                    }
                    return Ok(ParamJson::List(list));
                }
            }
        }
        Ok(match nums {
            Some(nums) => ParamJson::Nums(nums),
            None if floats.is_empty() => ParamJson::List(Vec::new()),
            None => {
                floats.shrink_to_fit();
                ParamJson::Floats(floats)
            }
        })
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<ParamJson, A::Error> {
        let mut out = BTreeMap::new();
        while let Some((key, value)) = map.next_entry::<String, ParamJson>()? {
            out.insert(key, value);
        }
        Ok(ParamJson::Map(out))
    }
}

impl<'de> Deserialize<'de> for ParamJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ValueVisitor)
    }
}

struct MapVisitor;

impl<'de> Visitor<'de> for MapVisitor {
    type Value = BTreeMap<String, ParamJson>;

    // The tree path's `serde_json::Map` says the same.
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a map")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(BTreeMap::new())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = BTreeMap::new();
        while let Some((key, value)) = map.next_entry::<String, ParamJson>()? {
            out.insert(key, value);
        }
        Ok(out)
    }
}

impl<'de> Deserialize<'de> for ParamMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if !compact_enabled() {
            return serde_json::Map::deserialize(deserializer).map(ParamMap::Legacy);
        }
        let map = deserializer.deserialize_map(MapVisitor)?;
        COMPACT_REQUESTS.fetch_add(1, Ordering::Relaxed);
        Ok(ParamMap::Compact(map))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn both(text: &str) -> (Result<Params, String>, Result<Params, String>) {
        let compact: ParamMap = serde_json::from_str(text).unwrap();
        let legacy: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(text).unwrap();
        (compact.to_runtime(), crate::params_from_json(&legacy))
    }

    #[test]
    fn number_arrays_are_flat_and_convert_like_the_tree() {
        let compact: ParamMap =
            serde_json::from_str(r#"{"v": [0.5, -1.25, 3e2], "m": [1, 2.5, -3], "e": []}"#)
                .unwrap();
        if let ParamMap::Compact(entries) = &compact {
            assert!(matches!(entries["v"], ParamJson::Floats(ref f) if f.len() == 3));
            assert!(matches!(entries["m"], ParamJson::Nums(ref n) if n.len() == 3));
        }
        for text in [
            r#"{"v": [0.5, -1.25, 3e2], "m": [1, 2.5, -3], "e": [], "n": null}"#,
            r#"{"rows": [{"id": 1, "emb": [0.1, 0.2]}, {"id": 2, "emb": [1, 0.5]}]}"#,
            r#"{"mixed": [1.5, "a", [2, 3], {"k": [0.25]}, true, null]}"#,
            r#"{"dup": 1, "dup": 2, "x": {"a": 1, "a": [3.5]}}"#,
            r#"{"big": -9223372036854775808, "f": 1.0, "z": -0}"#,
            r#"{"p": {"$f32_b64": "AACAPwAAAEA="}, "q": {"$f32_b64": "AACAPwAAAEA=", "x": 1}}"#,
        ] {
            let (compact, legacy) = both(text);
            assert!(compact.is_ok(), "{text}");
            assert_eq!(format!("{compact:?}"), format!("{legacy:?}"), "{text}");
        }
    }

    #[test]
    fn the_400_messages_are_unchanged() {
        for text in [
            r#"{"v": [0.5, 18446744073709551615]}"#,
            r#"{"v": 18446744073709551615}"#,
            r#"{"rows": [{"emb": [1, 9223372036854775808]}]}"#,
            r#"{"p": {"$f32_b64": "not base64!"}}"#,
            r#"{"p": {"$f32_b64": "AAAA"}}"#,
            r#"{"p": {"$f32_b64": 7}}"#,
            r#"{"a": 18446744073709551615, "b": {"$f32_b64": 7}}"#,
        ] {
            let (compact, legacy) = both(text);
            assert!(legacy.is_err(), "{text}");
            assert_eq!(compact.unwrap_err(), legacy.unwrap_err(), "{text}");
        }
        // A non-object `params` fails the same way.
        let compact = serde_json::from_str::<ParamMap>("[1, 2]").unwrap_err();
        let legacy = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>("[1, 2]")
            .unwrap_err();
        assert_eq!(compact.to_string(), legacy.to_string());
    }
}

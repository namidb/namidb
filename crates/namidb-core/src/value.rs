//! Owned property values used by ingest APIs.
//!
//! On the hot path we always go through Arrow batches; [`Value`] only exists
//! to give a friendly Rust-native shape to ad-hoc insertions and to feed the
//! ingest path before columnarisation.

use std::collections::BTreeMap;

use serde::de::{self, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// JSON object key used to tag a [`Value::Date`] when it round-trips
/// through `__overflow_json`. Picked to be reserved-by-convention so a
/// user property called `"$date"` doesn't collide with the wire form.
const TAG_DATE: &str = "$date";
/// Same idea for [`Value::DateTime`].
const TAG_DATETIME: &str = "$datetime";
/// Tag for `Value::List(...)` — keeps the array shape from being
/// silently re-decoded as `Vec<f32>` and lets the deserializer recover
/// the heterogeneous element types.
const TAG_LIST: &str = "$list";
/// Tag for `Value::Map(...)` — disambiguates from the `{}` shape that
/// Date / DateTime already use.
const TAG_MAP: &str = "$map";
/// Tag for `Value::Bytes(...)`. Without this, `serde_json` encodes
/// bytes as an untagged number array and the deserialiser's
/// `visit_seq` cannot tell them apart from a `Vec<f32>` vector,
/// silently turning `b"\x00\x01\x02"` into `Vec([0.0, 1.0, 2.0])`
/// on the way back. The tagged form `{"$bytes": [0, 1, 2]}` keeps
/// the type stable through `__overflow_json`.
const TAG_BYTES: &str = "$bytes";
/// Tag for `Value::VecI8 { codes, scale }`. The JSON form is
/// `{"$i8vec": [<scale>, [<codes>...]]}` so an int8-quantized vector keeps
/// its type (codes + per-vector scale) through `__overflow_json` and the WAL
/// instead of being re-decoded as a `Vec<f32>` via `visit_seq`.
const TAG_I8VEC: &str = "$i8vec";

/// A single property value. Loose, JSON-ish.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(String),
    Bytes(Vec<u8>),
    Vec(Vec<f32>),
    /// Int8-quantized vector: int8 `codes` plus the per-vector f32 `scale`,
    /// with `x_i ≈ codes_i * scale` (see [`crate::quantize`]). The in-memory
    /// form of a `DataType::Int8Vector` column; tagged `$i8vec` on the wire.
    VecI8 {
        codes: Vec<i8>,
        scale: f32,
    },
    /// Calendar date stored as days since 1970-01-01. Round-trips
    /// through Arrow `Date32`. Tagged as `{"$date": <days>}` in JSON
    /// so the typing survives the `__overflow_json` path.
    Date(i32),
    /// Wall-clock instant stored as microseconds since
    /// 1970-01-01T00:00:00Z. Round-trips through Arrow
    /// `Timestamp(Microsecond, UTC)`. Tagged as `{"$datetime": <us>}`
    /// in JSON for the same reason as [`Value::Date`].
    DateTime(i64),
    /// Heterogeneous list of values. Stored only through
    /// `__overflow_json` (declared properties stay in their typed
    /// column); the JSON shape is `{"$list": [v0, v1, ...]}` so a
    /// plain array can keep round-tripping as `Vec<f32>`.
    List(Vec<Value>),
    /// String-keyed map of values. JSON shape is
    /// `{"$map": {"k": v, ...}}` to keep `{}` reserved for the
    /// existing date/datetime tags.
    Map(BTreeMap<String, Value>),
    /// A list or map that a release before 3.8 stored nested deeper than
    /// this release builds in memory on its storage paths, kept as the exact
    /// JSON text it was stored as (see [`StoredJson`]). Only decoding a
    /// stored record that is nested past serde_json's default recursion
    /// limit produces it ([`with_stored_cut`]); it serializes back to the
    /// same bytes, so a flush, a compaction or an update of another
    /// property keeps it unchanged without walking it. Statements never see
    /// it: reads expand it ([`StoredJson::expand`]).
    Stored(StoredJson),
}

/// The deepest JSON nesting [`StoredJson::expand`] decodes: a list or map
/// 65,536 levels deep (each level is two JSON levels, `{"$list": [..]}`).
/// 3.7.0 aborted on its own write of a value about 45,000 levels deep, so
/// every value a release acknowledged is within it.
pub const STORED_JSON_EXPAND_MAX_NESTING: usize = 131_072;

/// A stored list or map kept as its exact stored JSON text (the tagged
/// form, `{"$list":[..]}` or `{"$map":{..}}`), with its JSON nesting.
pub struct StoredJson {
    text: Box<serde_json::value::RawValue>,
    nesting: usize,
}

impl StoredJson {
    /// Wrap the stored JSON text of one value. The text is checked to be
    /// one JSON value (serde_json checks it without recursion).
    pub fn from_text(text: String) -> Result<Self, serde_json::Error> {
        let nesting = json_nesting(text.as_bytes());
        Ok(StoredJson {
            text: serde_json::value::RawValue::from_string(text)?,
            nesting,
        })
    }

    /// The stored JSON text, exactly as it was stored.
    pub fn text(&self) -> &str {
        self.text.get()
    }

    /// JSON nesting (arrays and objects) of the stored text.
    pub fn nesting(&self) -> usize {
        self.nesting
    }

    /// The value as a [`Value`] tree, or an error when it nests past
    /// [`STORED_JSON_EXPAND_MAX_NESTING`]. Decoded on a thread of its own
    /// with a stack sized for that bound, so the caller's stack only holds
    /// the finished tree. Dropping, cloning or converting the tree recurses
    /// once per level: the statement threads (64 MiB) are sized for it.
    pub fn expand(&self) -> Result<Value, String> {
        if self.nesting > STORED_JSON_EXPAND_MAX_NESTING {
            return Err(format!(
                "a stored value nests {} JSON levels deep, past the {} this release reads",
                self.nesting, STORED_JSON_EXPAND_MAX_NESTING
            ));
        }
        let text = self.text.get();
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .name("namidb-stored-value".into())
                .stack_size(512 * 1024 * 1024)
                .spawn_scoped(scope, || {
                    let mut de = serde_json::Deserializer::from_str(text);
                    de.disable_recursion_limit();
                    let value = Value::deserialize(&mut de).map_err(|e| e.to_string())?;
                    de.end().map_err(|e| e.to_string())?;
                    Ok(value)
                })
                .map_err(|e| format!("could not start a stored-value decoder: {e}"))?
                .join()
                .map_err(|_| "stored-value decoder panicked".to_string())?
        })
    }
}

impl Clone for StoredJson {
    fn clone(&self) -> Self {
        StoredJson {
            text: self.text.clone(),
            nesting: self.nesting,
        }
    }
}

impl PartialEq for StoredJson {
    fn eq(&self, other: &Self) -> bool {
        self.text.get() == other.text.get()
    }
}

impl std::fmt::Debug for StoredJson {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoredJson")
            .field("bytes", &self.text.get().len())
            .field("nesting", &self.nesting)
            .finish()
    }
}

/// Deepest JSON nesting (arrays and objects) of `bytes`, outside strings.
/// Iterative.
pub fn json_nesting(bytes: &[u8]) -> usize {
    let (mut depth, mut deepest, mut in_string, mut escaped) = (0usize, 0usize, false, false);
    for &b in bytes {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'[' | b'{' => {
                depth += 1;
                deepest = deepest.max(depth);
            }
            b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    deepest
}

std::thread_local! {
    // Lists and maps a `Value` being decoded on this thread may still open
    // before the rest is kept as `Value::Stored`; `None` (the default)
    // decodes everything.
    static STORED_CUT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Run `decode` with every [`Value`] it deserializes on this thread cut at
/// `levels` levels of lists and maps (counted from the outermost `Value`):
/// a list or map below that is kept as [`Value::Stored`], its exact JSON
/// text, which serde_json skips without recursion. The tree built is at
/// most `levels` deep, whatever the stored depth, so nothing that walks it
/// later recurses past that.
pub fn with_stored_cut<T>(levels: usize, decode: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            STORED_CUT.with(|cut| cut.set(self.0));
        }
    }
    let _restore = Restore(STORED_CUT.with(|cut| cut.replace(Some(levels))));
    decode()
}

/// While cutting: `Some(true)` when the list or map being opened must be
/// kept as stored text, `Some(false)` when it is decoded (one level is
/// taken until the returned guard drops), `None` when not cutting.
fn enter_cut_level() -> (bool, Option<CutLevel>) {
    STORED_CUT.with(|cut| match cut.get() {
        None => (false, None),
        Some(0) => (true, None),
        Some(left) => {
            cut.set(Some(left - 1));
            (false, Some(CutLevel))
        }
    })
}

struct CutLevel;
impl Drop for CutLevel {
    fn drop(&mut self) {
        STORED_CUT.with(|cut| {
            if let Some(left) = cut.get() {
                cut.set(Some(left + 1));
            }
        });
    }
}

impl Value {
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// This value as an f32 embedding of dimension `dim`, the one reading
    /// every vector index build, delta and scan share.
    ///
    /// A dense [`Value::Vec`] is returned as is and an int8 [`Value::VecI8`]
    /// dequantized (`code * scale`), whatever their length: the callers apply
    /// their own dimension and finiteness checks to those. A [`Value::List`]
    /// whose elements are all numbers (`F64` or `I64`) and whose length is
    /// exactly `dim` is converted element-wise: that is how a bare JSON array
    /// is stored when no vector index covered the property at write time, and
    /// the write path coerces the same shape once an index exists. Anything
    /// else is `None`.
    pub fn embedding_f32(&self, dim: usize) -> Option<std::borrow::Cow<'_, [f32]>> {
        use std::borrow::Cow;
        match self {
            Value::Vec(vector) => Some(Cow::Borrowed(vector.as_slice())),
            Value::VecI8 { codes, scale } => Some(Cow::Owned(
                codes.iter().map(|code| f32::from(*code) * *scale).collect(),
            )),
            Value::List(items) if items.len() == dim && dim != 0 => items
                .iter()
                .map(|item| match item {
                    Value::F64(value) => Some(*value as f32),
                    Value::I64(value) => Some(*value as f32),
                    _ => None,
                })
                .collect::<Option<Vec<f32>>>()
                .map(Cow::Owned),
            _ => None,
        }
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}
impl From<i32> for Value {
    fn from(v: i32) -> Self {
        Value::I64(v as i64)
    }
}
impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::I64(v)
    }
}
impl From<f32> for Value {
    fn from(v: f32) -> Self {
        Value::F64(v as f64)
    }
}
impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::F64(v)
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::Str(v.to_owned())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::Str(v)
    }
}
impl From<Vec<f32>> for Value {
    fn from(v: Vec<f32>) -> Self {
        Value::Vec(v)
    }
}

// ── Serde wire format ────────────────────────────────────────────────
//
// Most variants serialise to their natural JSON shape (a number, a
// string, an array, ...). Date and DateTime are tagged as one-key
// objects so the typing survives a JSON round-trip; without the tag
// `serde(untagged)` would see a plain integer and parse it back as
// `Value::I64`, losing the type.

impl Serialize for Value {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Value::Null => s.serialize_unit(),
            Value::Bool(b) => s.serialize_bool(*b),
            Value::I64(n) => s.serialize_i64(*n),
            Value::F64(f) => s.serialize_f64(*f),
            Value::Str(v) => s.serialize_str(v),
            Value::Bytes(b) => {
                let mut m = s.serialize_map(Some(1))?;
                m.serialize_entry(TAG_BYTES, b)?;
                m.end()
            }
            Value::Vec(v) => v.serialize(s),
            Value::VecI8 { codes, scale } => {
                let mut m = s.serialize_map(Some(1))?;
                m.serialize_entry(TAG_I8VEC, &(*scale, codes))?;
                m.end()
            }
            Value::Date(d) => {
                let mut m = s.serialize_map(Some(1))?;
                m.serialize_entry(TAG_DATE, d)?;
                m.end()
            }
            Value::DateTime(us) => {
                let mut m = s.serialize_map(Some(1))?;
                m.serialize_entry(TAG_DATETIME, us)?;
                m.end()
            }
            Value::List(items) => {
                let mut m = s.serialize_map(Some(1))?;
                m.serialize_entry(TAG_LIST, items)?;
                m.end()
            }
            Value::Map(entries) => {
                let mut m = s.serialize_map(Some(1))?;
                m.serialize_entry(TAG_MAP, entries)?;
                m.end()
            }
            // The stored bytes, unchanged and without walking them.
            Value::Stored(stored) => stored.text.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for Value {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct ValueVisitor;
        impl<'de> Visitor<'de> for ValueVisitor {
            type Value = Value;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON scalar, array, or {$date|$datetime: N} map")
            }

            fn visit_unit<E>(self) -> Result<Value, E> {
                Ok(Value::Null)
            }
            fn visit_none<E>(self) -> Result<Value, E> {
                Ok(Value::Null)
            }
            fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Value, D2::Error> {
                Value::deserialize(d)
            }
            fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
                Ok(Value::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
                Ok(Value::I64(v))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
                Ok(Value::I64(v as i64))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
                Ok(Value::F64(v))
            }
            fn visit_str<E>(self, v: &str) -> Result<Value, E>
            where
                E: de::Error,
            {
                Ok(Value::Str(v.to_string()))
            }
            fn visit_string<E>(self, v: String) -> Result<Value, E> {
                Ok(Value::Str(v))
            }
            fn visit_bytes<E>(self, v: &[u8]) -> Result<Value, E> {
                Ok(Value::Bytes(v.to_vec()))
            }
            fn visit_byte_buf<E>(self, v: Vec<u8>) -> Result<Value, E> {
                Ok(Value::Bytes(v))
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
                // Float vectors round-trip through `Value::Vec`. JSON
                // arrays decode to `Vec<f32>` when every element is
                // numeric, falling back to an empty vec otherwise.
                let mut out = Vec::new();
                while let Some(item) = seq.next_element::<f64>()? {
                    out.push(item as f32);
                }
                Ok(Value::Vec(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
                let Some(key) = map.next_key::<String>()? else {
                    return Ok(Value::Null);
                };
                match key.as_str() {
                    TAG_DATE => {
                        let days: i32 = map.next_value()?;
                        // Reject extra keys to stay strict.
                        if map.next_key::<String>()?.is_some() {
                            return Err(de::Error::custom("$date map must have exactly one key"));
                        }
                        Ok(Value::Date(days))
                    }
                    TAG_DATETIME => {
                        let us: i64 = map.next_value()?;
                        if map.next_key::<String>()?.is_some() {
                            return Err(de::Error::custom(
                                "$datetime map must have exactly one key",
                            ));
                        }
                        Ok(Value::DateTime(us))
                    }
                    TAG_LIST | TAG_MAP if enter_cut_level().0 => {
                        let body: Box<serde_json::value::RawValue> = map.next_value()?;
                        if map.next_key::<String>()?.is_some() {
                            return Err(de::Error::custom(
                                "a tagged map must have exactly one key",
                            ));
                        }
                        let text = format!(
                            "{{{}:{}}}",
                            serde_json::to_string(key.as_str()).map_err(de::Error::custom)?,
                            body.get()
                        );
                        StoredJson::from_text(text)
                            .map(Value::Stored)
                            .map_err(de::Error::custom)
                    }
                    TAG_LIST => {
                        let _level = enter_cut_level().1;
                        let items: Vec<Value> = map.next_value()?;
                        if map.next_key::<String>()?.is_some() {
                            return Err(de::Error::custom("$list map must have exactly one key"));
                        }
                        Ok(Value::List(items))
                    }
                    TAG_MAP => {
                        let _level = enter_cut_level().1;
                        let entries: BTreeMap<String, Value> = map.next_value()?;
                        if map.next_key::<String>()?.is_some() {
                            return Err(de::Error::custom("$map map must have exactly one key"));
                        }
                        Ok(Value::Map(entries))
                    }
                    TAG_BYTES => {
                        let bytes: Vec<u8> = map.next_value()?;
                        if map.next_key::<String>()?.is_some() {
                            return Err(de::Error::custom("$bytes map must have exactly one key"));
                        }
                        Ok(Value::Bytes(bytes))
                    }
                    TAG_I8VEC => {
                        let (scale, codes): (f32, Vec<i8>) = map.next_value()?;
                        if map.next_key::<String>()?.is_some() {
                            return Err(de::Error::custom("$i8vec map must have exactly one key"));
                        }
                        Ok(Value::VecI8 { codes, scale })
                    }
                    other => Err(de::Error::unknown_field(
                        other,
                        &[
                            TAG_DATE,
                            TAG_DATETIME,
                            TAG_LIST,
                            TAG_MAP,
                            TAG_BYTES,
                            TAG_I8VEC,
                        ],
                    )),
                }
            }
        }
        d.deserialize_any(ValueVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_f32_reads_dense_quantized_and_numeric_lists_of_the_dimension() {
        assert_eq!(
            Value::Vec(vec![1.0, 2.0]).embedding_f32(3).as_deref(),
            Some(&[1.0, 2.0][..])
        );
        assert_eq!(
            Value::VecI8 {
                codes: vec![2, -4],
                scale: 0.5
            }
            .embedding_f32(2)
            .as_deref(),
            Some(&[1.0, -2.0][..])
        );
        let list = Value::List(vec![Value::F64(0.25), Value::I64(-1), Value::F64(2.0)]);
        assert_eq!(
            list.embedding_f32(3).as_deref(),
            Some(&[0.25, -1.0, 2.0][..])
        );
        assert_eq!(
            list.embedding_f32(4),
            None,
            "a wrong-dimension list is skipped"
        );
        assert_eq!(
            Value::List(vec![Value::F64(1.0), Value::Str("x".into())]).embedding_f32(2),
            None
        );
        assert_eq!(Value::List(Vec::new()).embedding_f32(0), None);
        assert_eq!(Value::Str("x".into()).embedding_f32(1), None);
    }

    #[test]
    fn value_from_primitives() {
        assert_eq!(Value::from(true), Value::Bool(true));
        assert_eq!(Value::from(42i32), Value::I64(42));
        assert_eq!(Value::from("hi"), Value::Str("hi".into()));
        assert_eq!(Value::from(vec![1.0f32, 2.0]), Value::Vec(vec![1.0, 2.0]));
    }

    fn round(v: &Value) -> Value {
        let s = serde_json::to_string(v).unwrap();
        serde_json::from_str(&s).unwrap()
    }

    #[test]
    fn value_serde_roundtrip_scalars() {
        for v in [
            Value::Null,
            Value::Bool(false),
            Value::Bool(true),
            Value::I64(-1_234_567_890_123),
            Value::F64(1.5),
            Value::Str("hello".into()),
            Value::Vec(vec![0.1, 0.2, 0.3]),
        ] {
            assert_eq!(round(&v), v);
        }
    }

    #[test]
    fn value_bytes_roundtrip_through_json() {
        let v = Value::Bytes(vec![0u8, 1, 2]);
        let json = serde_json::to_string(&v).unwrap();
        eprintln!("bytes serialized as: {json}");
        let back: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(back, v, "bytes must round-trip; got {back:?}");
    }

    #[test]
    fn value_vec_i8_roundtrips_through_json() {
        let v = Value::VecI8 {
            codes: vec![1, -2, 127, -127, 0],
            scale: 0.0123,
        };
        let json = serde_json::to_string(&v).unwrap();
        let back: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(back, v, "int8 vector must round-trip; got {back:?}");
        // It must NOT silently re-decode as a plain Vec<f32>.
        assert!(matches!(back, Value::VecI8 { .. }));
    }

    #[test]
    fn value_serde_roundtrip_date_and_datetime() {
        let d = Value::Date(20_597);
        assert_eq!(round(&d), d);
        let dt = Value::DateTime(1_779_625_845_000_000);
        assert_eq!(round(&dt), dt);
    }

    #[test]
    fn value_date_is_tagged_in_json() {
        let s = serde_json::to_string(&Value::Date(5)).unwrap();
        assert_eq!(s, r#"{"$date":5}"#);
        let s = serde_json::to_string(&Value::DateTime(42)).unwrap();
        assert_eq!(s, r#"{"$datetime":42}"#);
    }

    #[test]
    fn value_list_roundtrips_through_json() {
        let v = Value::List(vec![
            Value::I64(1),
            Value::Str("two".into()),
            Value::Bool(true),
            Value::List(vec![Value::I64(3), Value::I64(4)]),
        ]);
        assert_eq!(round(&v), v);
        // Ensure the tag is present so a plain array does not
        // accidentally re-decode this list as `Vec<f32>`.
        let s = serde_json::to_string(&v).unwrap();
        assert!(s.starts_with(r#"{"$list":"#), "got {s}");
    }

    #[test]
    fn value_map_roundtrips_through_json() {
        let mut m = BTreeMap::new();
        m.insert("name".to_string(), Value::Str("Ada".into()));
        m.insert("age".to_string(), Value::I64(36));
        m.insert(
            "tags".to_string(),
            Value::List(vec![Value::Str("rust".into())]),
        );
        let v = Value::Map(m);
        assert_eq!(round(&v), v);
        let s = serde_json::to_string(&v).unwrap();
        assert!(s.starts_with(r#"{"$map":"#), "got {s}");
    }

    /// The tagged JSON text of a value `levels` lists and maps deep, built
    /// without recursion: the shape of each level (a list, a list with a
    /// sibling scalar, a map with one or two entries) comes from `seed`.
    fn deep_text(levels: usize, mut seed: u64) -> String {
        let mut open = String::new();
        let mut close = Vec::new();
        for _ in 0..levels {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            match (seed >> 33) % 4 {
                0 => {
                    open.push_str(r#"{"$list":["#);
                    close.push("]}");
                }
                1 => {
                    open.push_str(r#"{"$list":[1.5,"#);
                    close.push(r#",{"$date":3}]}"#);
                }
                2 => {
                    open.push_str(r#"{"$map":{"k":"#);
                    close.push("}}");
                }
                _ => {
                    open.push_str(r#"{"$map":{"a\"b":null,"z":"#);
                    close.push("}}");
                }
            }
        }
        open.push_str(r#""leaf""#);
        while let Some(part) = close.pop() {
            open.push_str(part);
        }
        open
    }

    /// Deepest list/map nesting of a decoded tree, without recursion.
    fn tree_levels(value: &Value) -> usize {
        let mut deepest = 0;
        let mut stack = vec![(value, 0usize)];
        while let Some((value, depth)) = stack.pop() {
            deepest = deepest.max(depth);
            match value {
                Value::List(items) => stack.extend(items.iter().map(|v| (v, depth + 1))),
                Value::Map(entries) => stack.extend(entries.values().map(|v| (v, depth + 1))),
                _ => {}
            }
        }
        deepest
    }

    /// Fuzz-style: values up to 100,000 levels deep of random shapes decode
    /// under the cut on the test thread's own (small) stack, with serde_json's
    /// default recursion limit still on, into a tree no deeper than the cut,
    /// and serialize back to exactly the stored bytes. Dropping, cloning and
    /// comparing the result walks at most the cut.
    #[test]
    fn a_value_nested_100000_levels_decodes_under_the_cut_and_writes_back_the_same_bytes() {
        for (levels, seed) in [
            (33usize, 1u64),
            (64, 2),
            (1_000, 3),
            (10_000, 4),
            (50_000, 5),
            (100_000, 6),
        ] {
            let value = deep_text(levels, seed);
            let record = format!(r#"{{"v":{value},"w":7}}"#);
            assert_eq!(json_nesting(record.as_bytes()), 1 + 2 * levels);
            let decoded: BTreeMap<String, Value> =
                with_stored_cut(32, || serde_json::from_str(&record)).unwrap();
            assert!(tree_levels(&decoded["v"]) <= 32, "{levels}: cut tree");
            assert_eq!(decoded["w"], Value::I64(7));
            let copy = decoded.clone();
            assert_eq!(copy, decoded);
            let back = serde_json::to_string(&decoded).unwrap();
            assert!(back == record, "{levels} levels: bytes differ");
            // Without the cut a record this deep is refused, as before.
            if levels > 64 {
                assert!(serde_json::from_str::<BTreeMap<String, Value>>(&record).is_err());
            }
        }
    }

    /// Outside [`with_stored_cut`] nothing is kept as text, and a value
    /// within the cut decodes into the ordinary tree under it too.
    #[test]
    fn the_cut_leaves_shallow_values_alone() {
        let text = deep_text(20, 9);
        let plain: Value = serde_json::from_str(&text).unwrap();
        let cut: Value = with_stored_cut(32, || serde_json::from_str(&text)).unwrap();
        assert_eq!(plain, cut);
        assert!(!matches!(cut, Value::Stored(_)));
        assert_eq!(tree_levels(&plain), 20);
        // Cut at 5 levels: the rest is one stored value at level 5.
        let cut5: Value = with_stored_cut(5, || serde_json::from_str(&text)).unwrap();
        assert_eq!(tree_levels(&cut5), 5);
        assert_eq!(serde_json::to_string(&cut5).unwrap(), text);
        assert_ne!(cut5, plain);
    }

    /// A stored value reads back as the tree it was written as.
    #[test]
    fn a_stored_value_expands_to_the_tree_it_was_written_as() {
        std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn(|| {
                for levels in [40usize, 2_000] {
                    let text = deep_text(levels, 11);
                    let cut: Value = with_stored_cut(8, || serde_json::from_str(&text)).unwrap();
                    let mut de = serde_json::Deserializer::from_str(&text);
                    de.disable_recursion_limit();
                    let full = Value::deserialize(&mut de).unwrap();
                    // Find the stored part and expand it.
                    let mut node = &cut;
                    let stored = loop {
                        match node {
                            Value::Stored(stored) => break stored,
                            Value::List(items) => {
                                node = items
                                    .iter()
                                    .find(|v| {
                                        matches!(
                                            v,
                                            Value::List(_) | Value::Map(_) | Value::Stored(_)
                                        )
                                    })
                                    .unwrap()
                            }
                            Value::Map(entries) => {
                                node = entries
                                    .values()
                                    .find(|v| {
                                        matches!(
                                            v,
                                            Value::List(_) | Value::Map(_) | Value::Stored(_)
                                        )
                                    })
                                    .unwrap()
                            }
                            other => panic!("no stored part: {other:?}"),
                        }
                    };
                    let expanded = stored.expand().unwrap();
                    assert_eq!(serde_json::to_string(&expanded).unwrap(), stored.text());
                    assert_eq!(tree_levels(&full), levels);
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn value_plain_array_still_decodes_as_vec() {
        // Vec<f32> stays untagged so legacy JSON keeps round-tripping
        // without the `$list` marker. The deserializer's visit_seq
        // path is exercised by writing a bare array and reading it
        // back.
        let json = "[0.5, 1.5, 2.5]";
        let v: Value = serde_json::from_str(json).unwrap();
        assert_eq!(v, Value::Vec(vec![0.5, 1.5, 2.5]));
    }
}

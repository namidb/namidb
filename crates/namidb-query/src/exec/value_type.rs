//! 3.7: `valueType(x)`, the Cypher type name of a value as Neo4j 5 spells
//! it: `INTEGER NOT NULL`, `NULL`, `LIST<STRING NOT NULL | INTEGER NOT NULL>
//! NOT NULL`, `LIST<NOTHING> NOT NULL` for an empty list.
//!
//! A list's element type is the union of its elements' types, normalised as
//! Neo4j 5 does: members in the order BOOLEAN, STRING, INTEGER, FLOAT, DATE,
//! LOCAL TIME, ZONED TIME, LOCAL DATETIME, ZONED DATETIME, DURATION, POINT,
//! NODE, RELATIONSHIP, MAP, LIST (by inner type), PATH; `NOT NULL` dropped
//! from every member when an element is null; a `LIST<..>` member whose
//! element type another `LIST<..>` member already covers left out.
//!
//! NamiDB keeps a few values in fewer types than Neo4j: a `localdatetime()`
//! is a UTC datetime (`ZONED DATETIME`), a stored vector is a list of floats
//! and a byte array a list of integers.

use std::cmp::Ordering;

use super::value::RuntimeValue;

/// One member of a type union.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Ty {
    Bool,
    String,
    Integer,
    Float,
    Date,
    LocalTime,
    ZonedTime,
    // No LOCAL DATETIME: `localdatetime()` values are UTC datetimes here.
    ZonedDateTime,
    Duration,
    Point,
    Node,
    Rel,
    Map,
    List(Union),
    Path,
}

/// A union of member types; `nullable` without members is `NULL`, neither
/// is `NOTHING`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Union {
    members: Vec<Ty>,
    nullable: bool,
}

impl Ty {
    fn rank(&self) -> u8 {
        match self {
            Ty::Bool => 0,
            Ty::String => 1,
            Ty::Integer => 2,
            Ty::Float => 3,
            Ty::Date => 4,
            Ty::LocalTime => 5,
            Ty::ZonedTime => 6,
            Ty::ZonedDateTime => 8,
            Ty::Duration => 9,
            Ty::Point => 10,
            Ty::Node => 11,
            Ty::Rel => 12,
            Ty::Map => 13,
            Ty::List(_) => 14,
            Ty::Path => 15,
        }
    }

    fn order(&self, other: &Ty) -> Ordering {
        match (self, other) {
            (Ty::List(a), Ty::List(b)) => a.order(b),
            _ => self.rank().cmp(&other.rank()),
        }
    }

    /// Whether every value of `self` is a value of `other`.
    fn within(&self, other: &Ty) -> bool {
        match (self, other) {
            (Ty::List(a), Ty::List(b)) => a.within(b),
            _ => self == other,
        }
    }

    fn render(&self, out: &mut String) {
        out.push_str(match self {
            Ty::Bool => "BOOLEAN",
            Ty::String => "STRING",
            Ty::Integer => "INTEGER",
            Ty::Float => "FLOAT",
            Ty::Date => "DATE",
            Ty::LocalTime => "LOCAL TIME",
            Ty::ZonedTime => "ZONED TIME",
            Ty::ZonedDateTime => "ZONED DATETIME",
            Ty::Duration => "DURATION",
            Ty::Point => "POINT",
            Ty::Node => "NODE",
            Ty::Rel => "RELATIONSHIP",
            Ty::Map => "MAP",
            Ty::Path => "PATH",
            Ty::List(inner) => {
                out.push_str("LIST<");
                inner.render(out);
                out.push('>');
                return;
            }
        });
    }
}

impl Union {
    fn of_value(v: &RuntimeValue) -> Union {
        match ty_of(v) {
            Some(ty) => Union {
                members: vec![ty],
                nullable: false,
            },
            None => Union {
                members: Vec::new(),
                nullable: true,
            },
        }
    }

    fn add(&mut self, other: Union) {
        self.nullable |= other.nullable;
        for ty in other.members {
            if self.members.iter().any(|m| ty.within(m)) {
                continue;
            }
            self.members.retain(|m| !m.within(&ty));
            self.members.push(ty);
        }
    }

    fn sorted(mut self) -> Union {
        self.members.sort_by(Ty::order);
        self
    }

    fn within(&self, other: &Union) -> bool {
        (!self.nullable || other.nullable)
            && self
                .members
                .iter()
                .all(|m| other.members.iter().any(|o| m.within(o)))
    }

    fn order(&self, other: &Union) -> Ordering {
        for (a, b) in self.members.iter().zip(&other.members) {
            match a.order(b) {
                Ordering::Equal => {}
                decided => return decided,
            }
        }
        self.members
            .len()
            .cmp(&other.members.len())
            .then(self.nullable.cmp(&other.nullable))
    }

    fn render(&self, out: &mut String) {
        if self.members.is_empty() {
            out.push_str(if self.nullable { "NULL" } else { "NOTHING" });
            return;
        }
        for (i, ty) in self.members.iter().enumerate() {
            if i > 0 {
                out.push_str(" | ");
            }
            ty.render(out);
            if !self.nullable {
                out.push_str(" NOT NULL");
            }
        }
    }
}

fn list_of(items: impl Iterator<Item = Union>) -> Ty {
    let mut inner = Union::default();
    for item in items {
        inner.add(item);
    }
    Ty::List(inner.sorted())
}

/// The member type of a non-null value; `None` for null.
fn ty_of(v: &RuntimeValue) -> Option<Ty> {
    Some(match v {
        RuntimeValue::Null => return None,
        RuntimeValue::Bool(_) => Ty::Bool,
        RuntimeValue::Integer(_) => Ty::Integer,
        RuntimeValue::Float(_) => Ty::Float,
        RuntimeValue::String(_) => Ty::String,
        RuntimeValue::Date(_) => Ty::Date,
        RuntimeValue::DateTime(_) => Ty::ZonedDateTime,
        RuntimeValue::Time {
            offset: Some(_), ..
        } => Ty::ZonedTime,
        RuntimeValue::Time { offset: None, .. } => Ty::LocalTime,
        RuntimeValue::Duration(_) => Ty::Duration,
        RuntimeValue::Point(_) => Ty::Point,
        RuntimeValue::Node(_) => Ty::Node,
        RuntimeValue::Rel(_) => Ty::Rel,
        RuntimeValue::Map(_) => Ty::Map,
        RuntimeValue::Path(_) => Ty::Path,
        RuntimeValue::List(items) => list_of(items.iter().map(Union::of_value)),
        RuntimeValue::Vector(v) => list_of(
            (!v.is_empty())
                .then(|| Union::of_value(&RuntimeValue::Float(0.0)))
                .into_iter(),
        ),
        RuntimeValue::Vector8 { codes, .. } => list_of(
            (!codes.is_empty())
                .then(|| Union::of_value(&RuntimeValue::Float(0.0)))
                .into_iter(),
        ),
        RuntimeValue::Bytes(b) => list_of(
            (!b.is_empty())
                .then(|| Union::of_value(&RuntimeValue::Integer(0)))
                .into_iter(),
        ),
    })
}

/// `valueType(v)`.
pub(crate) fn value_type(v: &RuntimeValue) -> String {
    let mut out = String::new();
    Union::of_value(v).render(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn i(n: i64) -> RuntimeValue {
        RuntimeValue::Integer(n)
    }
    fn s(x: &str) -> RuntimeValue {
        RuntimeValue::String(x.into())
    }
    fn l(items: Vec<RuntimeValue>) -> RuntimeValue {
        RuntimeValue::List(items)
    }

    /// Expected strings are Neo4j 5.26's answers to the same values.
    #[test]
    fn matches_neo4j_5_names() {
        let map = RuntimeValue::Map(BTreeMap::from([("a".to_string(), i(1))]));
        let cases: Vec<(RuntimeValue, &str)> =
            vec![
            (i(1), "INTEGER NOT NULL"),
            (RuntimeValue::Float(1.5), "FLOAT NOT NULL"),
            (s("s"), "STRING NOT NULL"),
            (RuntimeValue::Bool(true), "BOOLEAN NOT NULL"),
            (RuntimeValue::Null, "NULL"),
            (map.clone(), "MAP NOT NULL"),
            (RuntimeValue::Date(0), "DATE NOT NULL"),
            (RuntimeValue::DateTime(0), "ZONED DATETIME NOT NULL"),
            (l(vec![i(1), i(2)]), "LIST<INTEGER NOT NULL> NOT NULL"),
            (
                l(vec![i(1), s("a")]),
                "LIST<STRING NOT NULL | INTEGER NOT NULL> NOT NULL",
            ),
            (l(vec![]), "LIST<NOTHING> NOT NULL"),
            (l(vec![i(1), RuntimeValue::Null]), "LIST<INTEGER> NOT NULL"),
            (l(vec![RuntimeValue::Null]), "LIST<NULL> NOT NULL"),
            (
                l(vec![l(vec![i(1)]), l(vec![s("a")])]),
                "LIST<LIST<STRING NOT NULL> NOT NULL | LIST<INTEGER NOT NULL> NOT NULL> NOT NULL",
            ),
            (
                l(vec![i(1), RuntimeValue::Float(1.5)]),
                "LIST<INTEGER NOT NULL | FLOAT NOT NULL> NOT NULL",
            ),
            (
                l(vec![i(1), s("a"), RuntimeValue::Bool(true)]),
                "LIST<BOOLEAN NOT NULL | STRING NOT NULL | INTEGER NOT NULL> NOT NULL",
            ),
            (
                l(vec![i(1), i(2), RuntimeValue::Null, s("x")]),
                "LIST<STRING | INTEGER> NOT NULL",
            ),
            (l(vec![l(vec![])]), "LIST<LIST<NOTHING> NOT NULL> NOT NULL"),
            (
                l(vec![l(vec![i(1)]), map.clone(), s("a")]),
                "LIST<STRING NOT NULL | MAP NOT NULL | LIST<INTEGER NOT NULL> NOT NULL> NOT NULL",
            ),
            (
                l(vec![l(vec![i(1)]), RuntimeValue::Null]),
                "LIST<LIST<INTEGER NOT NULL>> NOT NULL",
            ),
            (
                l(vec![l(vec![i(1), RuntimeValue::Null])]),
                "LIST<LIST<INTEGER> NOT NULL> NOT NULL",
            ),
            (
                l(vec![
                    l(vec![i(1)]),
                    l(vec![RuntimeValue::Float(1.5)]),
                    l(vec![RuntimeValue::Bool(true)]),
                    l(vec![]),
                ]),
                "LIST<LIST<BOOLEAN NOT NULL> NOT NULL | LIST<INTEGER NOT NULL> NOT NULL | \
                 LIST<FLOAT NOT NULL> NOT NULL> NOT NULL",
            ),
            (l(vec![map.clone(), RuntimeValue::Null]), "LIST<MAP> NOT NULL"),
            (
                l(vec![s("a"), l(vec![i(1)]), map, i(1)]),
                "LIST<STRING NOT NULL | INTEGER NOT NULL | MAP NOT NULL | \
                 LIST<INTEGER NOT NULL> NOT NULL> NOT NULL",
            ),
        ];
        for (v, want) in cases {
            assert_eq!(value_type(&v), want, "{v:?}");
        }
    }
}

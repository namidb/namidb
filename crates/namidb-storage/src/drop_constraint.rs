//! `DROP CONSTRAINT` — the undo of
//! [`WriterSession::create_unique_constraint_named`] (3.6 fddl, field item
//! F1).
//!
//! A metadata-only schema commit, like the create: the named [`Constraint`]
//! leaves `schema.constraints`, and for a single-property constraint the
//! property's `unique` flag (its backing index) is cleared in the same
//! commit. The write path stops enforcing the constraint, the planner stops
//! using its point lookup, and flush/compaction stop writing its unique
//! sidecar; sidecars already on SSTs are no longer read (every reader gates
//! on the schema flag) and disappear as those SSTs are compacted. A property
//! that also carries a `CREATE INDEX` keeps its equality index. Readers on an
//! earlier snapshot keep serving from it unchanged. No new manifest field is
//! written, so any earlier engine opens the store.

use namidb_core::{Constraint, ConstraintKind, Schema};

use super::WriterSession;
use crate::error::{Error, Result};

/// What `DROP CONSTRAINT` names: a constraint name, a `(label, properties)`
/// target (`ON (n:L) ASSERT n.p IS UNIQUE`), or both (they must agree).
#[derive(Debug, Clone, Copy)]
pub struct DropConstraintTarget<'a> {
    pub name: Option<&'a str>,
    pub label: Option<&'a str>,
    pub properties: &'a [String],
}

/// The constraint a drop resolved to.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Resolved {
    label: String,
    properties: Vec<String>,
    /// Position in `schema.constraints`; `None` for a legacy single-property
    /// `unique` flag that predates named constraints.
    position: Option<usize>,
}

fn resolve_by_name(schema: &Schema, name: &str) -> Option<Resolved> {
    if let Some(position) = schema.constraints.iter().position(|c| c.name == name) {
        let c = &schema.constraints[position];
        return Some(Resolved {
            label: c.label.clone(),
            properties: c.properties.clone(),
            position: Some(position),
        });
    }
    // A legacy flag is listed by SHOW CONSTRAINTS under its default name.
    for (label, def) in &schema.labels {
        for p in &def.properties {
            if !p.unique {
                continue;
            }
            let props = vec![p.name.clone()];
            if schema
                .constraint_matching(label, &props, ConstraintKind::Unique)
                .is_none()
                && Constraint::default_name(label, &props, ConstraintKind::Unique) == name
            {
                return Some(Resolved {
                    label: label.clone(),
                    properties: props,
                    position: None,
                });
            }
        }
    }
    None
}

fn resolve_by_target(schema: &Schema, label: &str, properties: &[String]) -> Option<Resolved> {
    if let Some(position) = schema
        .constraints
        .iter()
        .position(|c| c.matches(label, properties, ConstraintKind::Unique))
    {
        let c = &schema.constraints[position];
        return Some(Resolved {
            label: c.label.clone(),
            properties: c.properties.clone(),
            position: Some(position),
        });
    }
    let legacy = properties.len() == 1
        && schema
            .label(label)
            .and_then(|l| l.properties.iter().find(|p| p.name == properties[0]))
            .is_some_and(|p| p.unique);
    legacy.then(|| Resolved {
        label: label.to_string(),
        properties: properties.to_vec(),
        position: None,
    })
}

fn describe(target: &DropConstraintTarget<'_>) -> String {
    match (target.name, target.label) {
        (Some(name), _) => format!("named `{name}`"),
        (None, Some(label)) => format!("on {label}({})", target.properties.join(", ")),
        (None, None) => "with no name or target".to_string(),
    }
}

/// The schema after dropping `resolved`: the constraint entry goes, and a
/// single-property constraint's `unique` flag is cleared unless another
/// uniqueness constraint over the same `(label, property)` remains.
fn schema_without(schema: &Schema, resolved: &Resolved) -> Schema {
    let mut next = schema.clone();
    if let Some(position) = resolved.position {
        next.constraints.remove(position);
    }
    if resolved.properties.len() == 1 {
        let still_unique = next
            .constraint_matching(
                &resolved.label,
                &resolved.properties,
                ConstraintKind::Unique,
            )
            .is_some();
        if !still_unique {
            if let Some(def) = next.labels.get_mut(&resolved.label) {
                if let Some(p) = def
                    .properties
                    .iter_mut()
                    .find(|p| p.name == resolved.properties[0])
                {
                    p.unique = false;
                }
            }
        }
    }
    next
}

impl WriterSession {
    /// `DROP CONSTRAINT name [IF EXISTS]` /
    /// `DROP CONSTRAINT ON (n:L) ASSERT n.p IS UNIQUE`: remove a uniqueness
    /// constraint and its backing index in one metadata-only commit. A missing
    /// constraint is an error, or a no-op success returning the current
    /// version with `if_exists`. When both a name and a target are given they
    /// must name the same constraint. Returns the new manifest version.
    pub async fn drop_unique_constraint(
        &mut self,
        target: DropConstraintTarget<'_>,
        if_exists: bool,
    ) -> Result<u64> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        let schema = &self.current.manifest.schema;
        let by_name = target.name.map(|name| resolve_by_name(schema, name));
        let by_target = target
            .label
            .map(|label| resolve_by_target(schema, label, target.properties));
        let resolved = match (by_name, by_target) {
            (Some(Some(a)), Some(Some(b))) if a != b => {
                return Err(Error::precondition(format!(
                    "constraint `{}` is not the uniqueness constraint on {}({})",
                    target.name.unwrap_or_default(),
                    target.label.unwrap_or_default(),
                    target.properties.join(", ")
                )));
            }
            (Some(Some(a)), Some(Some(_))) => Some(a),
            // Both given and one of them missing: nothing matches both.
            (Some(_), Some(_)) => None,
            (Some(found), None) | (None, Some(found)) => found,
            (None, None) => {
                return Err(Error::precondition(
                    "DROP CONSTRAINT needs a constraint name or an ON (n:Label) target",
                ));
            }
        };
        let Some(resolved) = resolved else {
            if if_exists {
                return Ok(self.current.manifest.version);
            }
            return Err(Error::precondition(format!(
                "no uniqueness constraint {} exists",
                describe(&target)
            )));
        };
        let next = schema_without(schema, &resolved);
        // Same commit tail as the other property DDL: retire any search
        // generation whose catalog signature changed, reset the logical
        // property and unique-probe caches, republish.
        self.commit_schema_ddl(next).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use namidb_core::{DataType, LabelDef, PropertyDef};

    fn schema_with(constraints: Vec<Constraint>, unique: &[(&str, &str)]) -> Schema {
        let mut schema = Schema::default();
        for (label, prop) in unique {
            let def = schema
                .labels
                .entry(label.to_string())
                .or_insert_with(|| LabelDef {
                    name: label.to_string(),
                    properties: Vec::new(),
                });
            let mut p = PropertyDef::new(*prop, DataType::Utf8, true).unwrap();
            p.unique = true;
            def.properties.push(p);
        }
        schema.constraints = constraints;
        schema
    }

    fn unique(name: &str, label: &str, props: &[&str]) -> Constraint {
        Constraint {
            name: name.into(),
            label: label.into(),
            properties: props.iter().map(|p| p.to_string()).collect(),
            kind: ConstraintKind::Unique,
        }
    }

    #[test]
    fn named_single_property_drop_clears_the_flag() {
        let schema = schema_with(vec![unique("uq", "A", &["k"])], &[("A", "k")]);
        let resolved = resolve_by_name(&schema, "uq").unwrap();
        let next = schema_without(&schema, &resolved);
        assert!(next.constraints.is_empty());
        assert!(!next.labels["A"].properties[0].unique);
    }

    #[test]
    fn target_resolves_composite_order_independently() {
        let schema = schema_with(vec![unique("c", "A", &["a", "b"])], &[]);
        let props = vec!["b".to_string(), "a".to_string()];
        let resolved = resolve_by_target(&schema, "A", &props).unwrap();
        assert_eq!(resolved.position, Some(0));
        assert!(schema_without(&schema, &resolved).constraints.is_empty());
    }

    #[test]
    fn legacy_flag_resolves_by_default_name_and_target() {
        let schema = schema_with(vec![], &[("A", "k")]);
        let by_name = resolve_by_name(&schema, "uniq_A_k").unwrap();
        let by_target = resolve_by_target(&schema, "A", &["k".to_string()]).unwrap();
        assert_eq!(by_name, by_target);
        assert!(!schema_without(&schema, &by_name).labels["A"].properties[0].unique);
        assert!(resolve_by_name(&schema, "uniq_A_other").is_none());
    }

    #[test]
    fn dropping_a_composite_keeps_a_single_property_flag() {
        let schema = schema_with(
            vec![unique("uq", "A", &["k"]), unique("c", "A", &["k", "j"])],
            &[("A", "k")],
        );
        let resolved = resolve_by_name(&schema, "c").unwrap();
        let next = schema_without(&schema, &resolved);
        assert_eq!(next.constraints.len(), 1);
        assert!(next.labels["A"].properties[0].unique);
    }
}

//! Row builders for `SHOW CONSTRAINTS` / `SHOW INDEXES`.
//!
//! These schema-introspection commands are intercepted out-of-band by the
//! server (and by the embedded Python client) — they never lower to a
//! `LogicalPlan`. The functions here turn the manifest schema into the same
//! [`Row`] shape an ordinary read produces, so the existing result-serialisation
//! paths (HTTP JSON, Bolt records, Python `QueryResult`) carry them unchanged.

use namidb_core::schema::{Constraint, ConstraintKind, Schema};
use namidb_storage::Manifest;

use super::row::Row;
use super::value::RuntimeValue;

/// Column order for both `SHOW` statements (a Neo4j-compatible subset).
pub fn show_schema_columns() -> Vec<String> {
    ["name", "type", "entityType", "labelsOrTypes", "properties"]
        .into_iter()
        .map(String::from)
        .collect()
}

/// Column order for `SHOW INDEXES`: the schema columns plus `state`
/// (`ONLINE`, or `BUILDING` while a vector or full-text index cannot serve a
/// search natively yet), `populationPercent` (100 when online, otherwise
/// the progress of the build that will activate it; 0 until one starts) and
/// `migrationPercent`: null, except for an `ONLINE` index whose base is still
/// in a legacy format a background rebuild is replacing (a full-text index
/// built by an engine before FT4), where it is that rebuild's progress (0
/// until it starts). Such an index serves natively during the migration.
pub fn show_indexes_columns() -> Vec<String> {
    let mut columns = show_schema_columns();
    columns.extend(["state", "populationPercent", "migrationPercent"].map(String::from));
    columns
}

fn str_list(items: &[String]) -> RuntimeValue {
    RuntimeValue::List(items.iter().cloned().map(RuntimeValue::String).collect())
}

fn schema_row(name: String, kind: &str, label: String, properties: &[String]) -> Row {
    Row::new()
        .with("name", RuntimeValue::String(name))
        .with("type", RuntimeValue::String(kind.to_string()))
        .with("entityType", RuntimeValue::String("NODE".into()))
        .with("labelsOrTypes", str_list(&[label]))
        .with("properties", str_list(properties))
}

/// Rows for `SHOW CONSTRAINTS`, built from the manifest schema. Lists every
/// named constraint plus a synthesized row for any legacy single-property
/// `unique` flag that predates named constraints, so older manifests still
/// report. Sorted by name for a stable result order.
pub fn show_constraints_rows(schema: &Schema) -> Vec<Row> {
    let mut entries: Vec<(String, &'static str, String, Vec<String>)> = Vec::new();
    for c in schema.constraints() {
        entries.push((
            c.name.clone(),
            c.kind.as_str(),
            c.label.clone(),
            c.properties.clone(),
        ));
    }
    for (label, def) in &schema.labels {
        for p in &def.properties {
            if p.unique {
                let props = vec![p.name.clone()];
                if schema
                    .constraint_matching(label, &props, ConstraintKind::Unique)
                    .is_none()
                {
                    let name = Constraint::default_name(label, &props, ConstraintKind::Unique);
                    entries.push((name, ConstraintKind::Unique.as_str(), label.clone(), props));
                }
            }
        }
    }
    entries.sort();
    entries
        .into_iter()
        .map(|(name, kind, label, props)| schema_row(name, kind, label, &props))
        .collect()
}

/// Rows for `SHOW INDEXES`, built from the full manifest: equality (property)
/// indexes from the schema, plus the named vector and full-text descriptors.
/// Sorted by name for a stable result order.
/// Name prefix of the indexes the engine creates on its own
/// (`auto_index_<label>_<property>`).
pub const AUTO_INDEX_PREFIX: &str = "auto_index_";

pub fn show_indexes_rows(manifest: &Manifest) -> Vec<Row> {
    use namidb_storage::search_lsm::SearchLsmKind;
    use namidb_storage::search_progress::{index_status, IndexState, IndexStatus};
    let mut entries: Vec<(String, &'static str, String, Vec<String>)> = Vec::new();
    for (label, def) in &manifest.schema.labels {
        for p in &def.properties {
            // A unique property IS index-backed (flush unions
            // `indexed || unique` into one equality sidecar and the planner
            // point-lookup relies on it), so it belongs in SHOW INDEXES —
            // previously a database with only unique constraints reported
            // `[]` and tooling could not discover its keys. One sidecar,
            // one row: the constraint-named row wins over the flag row.
            if p.unique {
                let props = vec![p.name.clone()];
                let name = manifest
                    .schema
                    .constraint_matching(label, &props, ConstraintKind::Unique)
                    .map(|c| c.name.clone())
                    .unwrap_or_else(|| {
                        Constraint::default_name(label, &props, ConstraintKind::Unique)
                    });
                entries.push((name, "RANGE", label.clone(), props));
            } else if p.indexed && p.auto_indexed {
                // Created by the engine for a filter that scanned without
                // an index: same sidecar, named so listings tell them apart.
                let name = format!("{AUTO_INDEX_PREFIX}{label}_{}", p.name);
                entries.push((name, "RANGE", label.clone(), vec![p.name.clone()]));
            } else if p.indexed {
                let name = format!("index_{label}_{}", p.name);
                entries.push((name, "RANGE", label.clone(), vec![p.name.clone()]));
            }
        }
    }
    // Composite UNIQUE constraints are deliberately absent: they are
    // enforced by tuple scan on write and have no backing lookup structure,
    // so listing them would advertise a plan route that does not exist.
    // Composite equality indexes carry their persisted name and their
    // DECLARATION-ordered property list.
    for index in &manifest.schema.indexes {
        entries.push((
            index.name.clone(),
            "RANGE",
            index.label.clone(),
            index.properties.clone(),
        ));
    }
    for vi in &manifest.vector_indexes {
        entries.push((
            vi.name.clone(),
            "VECTOR",
            vi.label.clone(),
            vec![vi.property.clone()],
        ));
    }
    for ti in &manifest.text_indexes {
        entries.push((
            ti.name.clone(),
            "FULLTEXT",
            ti.label.clone(),
            ti.properties.clone(),
        ));
    }
    entries.sort();
    let mut rows: Vec<(String, Row)> = entries
        .into_iter()
        .map(|(name, kind, label, props)| {
            let key = name.clone();
            let status = match kind {
                "VECTOR" => index_status(manifest, SearchLsmKind::Vector, &name),
                "FULLTEXT" => index_status(manifest, SearchLsmKind::Text, &name),
                // An automatic index serves lookups once every SST of the
                // label carries its sidecar; until then it is still being
                // built by compaction.
                "RANGE" if name.starts_with(AUTO_INDEX_PREFIX) && props.len() == 1 => {
                    let population =
                        namidb_storage::property_index_population(manifest, &label, &props[0]);
                    IndexStatus {
                        state: if population >= 1.0 {
                            IndexState::Online
                        } else {
                            IndexState::Building
                        },
                        percent: (population * 100.0).min(100.0),
                        migration_percent: None,
                    }
                }
                _ => IndexStatus {
                    state: IndexState::Online,
                    percent: 100.0,
                    migration_percent: None,
                },
            };
            let round = |percent: f64| RuntimeValue::Float((percent * 10.0).round() / 10.0);
            let row = schema_row(name, kind, label, &props)
                .with("state", RuntimeValue::String(status.state.as_str().into()))
                .with("populationPercent", round(status.percent))
                .with(
                    "migrationPercent",
                    status.migration_percent.map_or(RuntimeValue::Null, round),
                );
            (key, row)
        })
        .collect();
    // Relationship-property indexes: online once every forward SST of the
    // type carries the sidecar (compaction builds it for older data).
    for index in &manifest.relationship_indexes {
        let population =
            namidb_storage::rel_index::population(manifest, &index.edge_type, &index.property);
        let state = if population >= 1.0 {
            IndexState::Online
        } else {
            IndexState::Building
        };
        let row = schema_row(
            index.name.clone(),
            "RANGE",
            index.edge_type.clone(),
            std::slice::from_ref(&index.property),
        )
        .with("entityType", RuntimeValue::String("RELATIONSHIP".into()))
        .with("state", RuntimeValue::String(state.as_str().into()))
        .with(
            "populationPercent",
            RuntimeValue::Float(((population * 1000.0).round() / 10.0).min(100.0)),
        )
        .with("migrationPercent", RuntimeValue::Null);
        rows.push((index.name.clone(), row));
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows.into_iter().map(|(_, row)| row).collect()
}

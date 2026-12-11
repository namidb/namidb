//! Row builders for `SHOW CONSTRAINTS` / `SHOW INDEXES`.
//!
//! These schema-introspection commands are intercepted out-of-band by the
//! server (and by the embedded Python client) — they never lower to a
//! `LogicalPlan`. The functions here turn the manifest schema into the same
//! [`Row`] shape an ordinary read produces, so the existing result-serialisation
//! paths (HTTP JSON, Bolt records, Python `QueryResult`) carry them unchanged.

use std::collections::BTreeMap;

use namidb_core::schema::{Constraint, ConstraintKind, Schema};
use namidb_storage::manifest::{TextIndexDescriptor, VectorIndexDescriptor, VectorMetric};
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
///
/// 3.8 appends three columns (after the 3.7 ones, so positional clients keep
/// working):
///
/// - `analyzer`: for a `FULLTEXT` index, the analyzer it serves with now
///   (`exact`, `folded`, `spanish` or `english`); null for other types. An
///   index created before 3.5.2 reports `exact`.
/// - `analyzerState`: for a `FULLTEXT` index, `CHOSEN` (the analyzer was
///   chosen at CREATE or by an ALTER), `LEGACY` (created before 3.5.2 with
///   no analyzer chosen: it serves `exact` and waits for the background
///   migration to `folded`), or `PENDING` (an `ALTER FULLTEXT INDEX` asked for
///   another analyzer and the rebuild has not installed yet). The server
///   that runs the migration refines `LEGACY` / `PENDING` with
///   `MIGRATING` (the rebuild runs now), `MIGRATION_FAILED` (it failed
///   five times and this process stopped trying until restart) or
///   `MIGRATION_OFF` (`NAMIDB_TEXT_REANALYSIS=0`). Null for other types.
/// - `options`: the index configuration in Neo4j's shape,
///   `{indexProvider, indexConfig}`: `fulltext.analyzer`,
///   `fulltext.stopwords` and `fulltext.stopword_gaps` (plus
///   `fulltext.pending_analyzer` and `fulltext.pending_stopwords` while an
///   ALTER is pending) for `FULLTEXT`; `vector.dimensions` and
///   `vector.similarity_function` for `VECTOR`; `{}` for `RANGE`. Neo4j
///   lists `options` only under `YIELD *`; here it is a default column.
pub fn show_indexes_columns() -> Vec<String> {
    let mut columns = show_schema_columns();
    columns.extend(
        [
            "state",
            "populationPercent",
            "migrationPercent",
            "analyzer",
            "analyzerState",
            "options",
        ]
        .map(String::from),
    );
    columns
}

/// `analyzerState` of a full-text index as the manifest alone tells it (see
/// [`show_indexes_columns`]).
pub fn text_analyzer_state(descriptor: &TextIndexDescriptor) -> &'static str {
    if descriptor.pending_analyzer.is_some() {
        "PENDING"
    } else if descriptor.is_legacy_analyzer() {
        "LEGACY"
    } else {
        "CHOSEN"
    }
}

fn options_map(provider: &str, config: BTreeMap<String, RuntimeValue>) -> RuntimeValue {
    let mut options = BTreeMap::new();
    options.insert(
        "indexProvider".to_string(),
        RuntimeValue::String(provider.to_string()),
    );
    options.insert("indexConfig".to_string(), RuntimeValue::Map(config));
    RuntimeValue::Map(options)
}

fn text_options(descriptor: &TextIndexDescriptor) -> RuntimeValue {
    let analyzer = descriptor.effective_analyzer();
    let mut config = BTreeMap::new();
    config.insert(
        "fulltext.analyzer".to_string(),
        RuntimeValue::String(analyzer.as_str().to_string()),
    );
    config.insert(
        "fulltext.stopwords".to_string(),
        RuntimeValue::Bool(analyzer.stopwords()),
    );
    config.insert(
        "fulltext.stopword_gaps".to_string(),
        RuntimeValue::Bool(analyzer.stopword_gaps()),
    );
    if let Some(pending) = descriptor.pending_analyzer {
        config.insert(
            "fulltext.pending_analyzer".to_string(),
            RuntimeValue::String(pending.as_str().to_string()),
        );
        config.insert(
            "fulltext.pending_stopwords".to_string(),
            RuntimeValue::Bool(pending.stopwords()),
        );
    }
    options_map("fulltext-1.0", config)
}

fn vector_options(descriptor: &VectorIndexDescriptor) -> RuntimeValue {
    let mut config = BTreeMap::new();
    config.insert(
        "vector.dimensions".to_string(),
        RuntimeValue::Integer(i64::from(descriptor.dim)),
    );
    let similarity = match descriptor.metric {
        VectorMetric::Cosine => "COSINE",
        VectorMetric::Dot => "DOT",
        VectorMetric::Euclidean => "EUCLIDEAN",
    };
    config.insert(
        "vector.similarity_function".to_string(),
        RuntimeValue::String(similarity.to_string()),
    );
    options_map("vector-1.0", config)
}

fn range_options() -> RuntimeValue {
    options_map("range-1.0", BTreeMap::new())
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
    show_indexes_rows_with(manifest, &|_| None)
}

/// [`show_indexes_rows`] with a runtime overlay for the `analyzerState` of
/// full-text indexes: `runtime(name)` returns the state the process that runs
/// the background re-analysis knows (`MIGRATING`, `MIGRATION_FAILED`,
/// `MIGRATION_OFF`), or `None` to report the manifest state.
pub fn show_indexes_rows_with(
    manifest: &Manifest,
    runtime: &dyn Fn(&str) -> Option<&'static str>,
) -> Vec<Row> {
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
            let (analyzer, analyzer_state, options) = match kind {
                "FULLTEXT" => match manifest.text_indexes.iter().find(|ti| ti.name == name) {
                    Some(descriptor) => (
                        RuntimeValue::String(descriptor.effective_analyzer().as_str().into()),
                        RuntimeValue::String(
                            runtime(&name)
                                .unwrap_or_else(|| text_analyzer_state(descriptor))
                                .into(),
                        ),
                        text_options(descriptor),
                    ),
                    None => (RuntimeValue::Null, RuntimeValue::Null, RuntimeValue::Null),
                },
                "VECTOR" => (
                    RuntimeValue::Null,
                    RuntimeValue::Null,
                    manifest
                        .vector_indexes
                        .iter()
                        .find(|vi| vi.name == name)
                        .map_or(RuntimeValue::Null, vector_options),
                ),
                _ => (RuntimeValue::Null, RuntimeValue::Null, range_options()),
            };
            let row = schema_row(name, kind, label, &props)
                .with("state", RuntimeValue::String(status.state.as_str().into()))
                .with("populationPercent", round(status.percent))
                .with(
                    "migrationPercent",
                    status.migration_percent.map_or(RuntimeValue::Null, round),
                )
                .with("analyzer", analyzer)
                .with("analyzerState", analyzer_state)
                .with("options", options);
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
        .with("migrationPercent", RuntimeValue::Null)
        .with("analyzer", RuntimeValue::Null)
        .with("analyzerState", RuntimeValue::Null)
        .with("options", range_options());
        rows.push((index.name.clone(), row));
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows.into_iter().map(|(_, row)| row).collect()
}

#[cfg(test)]
mod tests {
    use namidb_storage::manifest::VectorQuantization;
    use namidb_storage::text::TextAnalyzer;

    use super::*;

    fn text(name: &str, analyzer: Option<TextAnalyzer>) -> TextIndexDescriptor {
        TextIndexDescriptor {
            analyzer,
            ..TextIndexDescriptor::new(name.into(), "Doc".into(), vec![name.into()])
        }
    }

    fn manifest() -> Manifest {
        let mut m = Manifest::empty(namidb_storage::Epoch::ZERO, uuid::Uuid::nil());
        m.text_indexes = vec![
            text("legacy_ft", None),
            text("exact_ft", Some(TextAnalyzer::Exact)),
            text("folded_ft", Some(TextAnalyzer::Folded)),
            text("spanish_ft", Some(TextAnalyzer::SpanishStopwordGaps)),
            TextIndexDescriptor {
                pending_analyzer: Some(TextAnalyzer::EnglishStopwords),
                ..text("pending_ft", Some(TextAnalyzer::Exact))
            },
        ];
        m.vector_indexes.push(VectorIndexDescriptor {
            name: "doc_emb".into(),
            label: "Doc".into(),
            property: "emb".into(),
            dim: 16,
            metric: VectorMetric::Cosine,
            r: 32,
            l_build: 64,
            alpha: 1.2,
            quantization: VectorQuantization::None,
        });
        m
    }

    fn row<'r>(rows: &'r [Row], name: &str) -> &'r Row {
        rows.iter()
            .find(|row| row.get("name") == Some(&RuntimeValue::String(name.into())))
            .unwrap_or_else(|| panic!("no row {name}"))
    }

    fn string(row: &Row, column: &str) -> Option<String> {
        match row.get(column) {
            Some(RuntimeValue::String(value)) => Some(value.clone()),
            Some(RuntimeValue::Null) => None,
            other => panic!("{column} is {other:?}"),
        }
    }

    fn options_of(row: &Row) -> (String, BTreeMap<String, RuntimeValue>) {
        let Some(RuntimeValue::Map(options)) = row.get("options") else {
            panic!("options is not a map: {row:?}");
        };
        let Some(RuntimeValue::String(provider)) = options.get("indexProvider") else {
            panic!("no indexProvider: {options:?}");
        };
        let Some(RuntimeValue::Map(config)) = options.get("indexConfig") else {
            panic!("no indexConfig: {options:?}");
        };
        (provider.clone(), config.clone())
    }

    #[test]
    fn the_analyzer_columns_follow_the_37_columns() {
        assert_eq!(
            show_indexes_columns(),
            [
                "name",
                "type",
                "entityType",
                "labelsOrTypes",
                "properties",
                "state",
                "populationPercent",
                "migrationPercent",
                "analyzer",
                "analyzerState",
                "options",
            ]
        );
    }

    #[test]
    fn fulltext_rows_report_analyzer_state_and_options() {
        let rows = show_indexes_rows(&manifest());
        let expect = |name: &str, analyzer: &str, state: &str, stopwords: bool, gaps: bool| {
            let row = row(&rows, name);
            assert_eq!(string(row, "analyzer").as_deref(), Some(analyzer), "{name}");
            assert_eq!(
                string(row, "analyzerState").as_deref(),
                Some(state),
                "{name}"
            );
            let (provider, config) = options_of(row);
            assert_eq!(provider, "fulltext-1.0");
            assert_eq!(
                config.get("fulltext.analyzer"),
                Some(&RuntimeValue::String(analyzer.into()))
            );
            assert_eq!(
                config.get("fulltext.stopwords"),
                Some(&RuntimeValue::Bool(stopwords))
            );
            assert_eq!(
                config.get("fulltext.stopword_gaps"),
                Some(&RuntimeValue::Bool(gaps))
            );
            config
        };
        // Created before 3.5.2: serves `exact`, waits for the migration.
        let legacy = expect("legacy_ft", "exact", "LEGACY", false, false);
        assert!(!legacy.contains_key("fulltext.pending_analyzer"));
        expect("exact_ft", "exact", "CHOSEN", false, false);
        expect("folded_ft", "folded", "CHOSEN", false, false);
        expect("spanish_ft", "spanish", "CHOSEN", true, true);
        // An ALTER is pending: the serving analyzer, and the requested one.
        let pending = expect("pending_ft", "exact", "PENDING", false, false);
        assert_eq!(
            pending.get("fulltext.pending_analyzer"),
            Some(&RuntimeValue::String("english".into()))
        );
        assert_eq!(
            pending.get("fulltext.pending_stopwords"),
            Some(&RuntimeValue::Bool(true))
        );
    }

    #[test]
    fn vector_and_range_rows_have_options_and_no_analyzer() {
        let mut m = manifest();
        m.schema = namidb_core::schema::SchemaBuilder::new()
            .label(namidb_core::schema::LabelDef {
                name: "Doc".into(),
                properties: vec![namidb_core::schema::PropertyDef::new(
                    "key",
                    namidb_core::schema::DataType::Utf8,
                    false,
                )
                .unwrap()
                .with_indexed(true)],
            })
            .unwrap()
            .build();
        let rows = show_indexes_rows(&m);
        let vector = row(&rows, "doc_emb");
        assert_eq!(string(vector, "analyzer"), None);
        assert_eq!(string(vector, "analyzerState"), None);
        let (provider, config) = options_of(vector);
        assert_eq!(provider, "vector-1.0");
        assert_eq!(
            config.get("vector.dimensions"),
            Some(&RuntimeValue::Integer(16))
        );
        assert_eq!(
            config.get("vector.similarity_function"),
            Some(&RuntimeValue::String("COSINE".into()))
        );
        let range = row(&rows, "index_Doc_key");
        assert_eq!(string(range, "analyzer"), None);
        assert_eq!(string(range, "analyzerState"), None);
        let (provider, config) = options_of(range);
        assert_eq!(provider, "range-1.0");
        assert!(config.is_empty());
    }

    #[test]
    fn the_runtime_overlay_replaces_only_the_states_it_knows() {
        let m = manifest();
        let rows = show_indexes_rows_with(&m, &|name| match name {
            "legacy_ft" => Some("MIGRATION_FAILED"),
            "pending_ft" => Some("MIGRATING"),
            _ => None,
        });
        assert_eq!(
            string(row(&rows, "legacy_ft"), "analyzerState").as_deref(),
            Some("MIGRATION_FAILED")
        );
        assert_eq!(
            string(row(&rows, "pending_ft"), "analyzerState").as_deref(),
            Some("MIGRATING")
        );
        assert_eq!(
            string(row(&rows, "exact_ft"), "analyzerState").as_deref(),
            Some("CHOSEN")
        );
        // Never on a non-text row.
        assert_eq!(string(row(&rows, "doc_emb"), "analyzerState"), None);
    }
}

//! Batched unique-key seeding for `CREATE` (3.6 fw1, field item P3).
//!
//! `CREATE` checks every declared unique key of the node it creates, one row
//! at a time. When the writer's unique index could not answer a key, the
//! check used to populate the whole `(label, property)` map with one label
//! scan, whose cost grows with the graph; a per-row point probe instead costs
//! one probe pass per row. Seeding the keys of all the operator's input rows
//! in one batched probe first makes every per-row check an index hit.
//!
//! Seeding is an accelerator only: an expression that fails or yields a
//! non-String value skips it, and the per-row checks keep their exact
//! semantics (and error reporting).

use namidb_storage::WriterSession;

use super::expr::{evaluate, Params};
use super::row::Row;
use super::value::RuntimeValue;
use super::walker::ExecError;
use crate::plan::logical::CreateElement;

/// Seed the single-String unique keys `elements` will check for `rows`.
pub(crate) async fn preseed_create_unique_keys(
    elements: &[CreateElement],
    rows: &[Row],
    writer: &WriterSession,
    params: &Params,
) -> Result<(), ExecError> {
    if rows.len() < 2 || !namidb_storage::unique_point_seed_enabled() {
        return Ok(());
    }
    // (label, property, value expression) of every unique key a created node
    // carries as an explicit property.
    let mut work = Vec::new();
    {
        let schema = writer.schema();
        for element in elements {
            let CreateElement::Node {
                labels, properties, ..
            } = element
            else {
                continue;
            };
            for label in labels {
                let Some(def) = schema.label(label) else {
                    continue;
                };
                for property in def.properties.iter().filter(|p| p.unique) {
                    if let Some((_, expr)) = properties.iter().find(|(k, _)| *k == property.name) {
                        work.push((label.clone(), property.name.clone(), expr));
                    }
                }
            }
        }
    }
    for (label, property, expr) in work {
        let mut values = Vec::with_capacity(rows.len());
        // 3.6 c-write (stress-4): integer, float, boolean, date and bytes
        // keys are seeded too, through the any-type point seed.
        let mut others: Vec<Vec<namidb_core::Value>> = Vec::new();
        for row in rows {
            match evaluate(expr, row, params) {
                Ok(RuntimeValue::String(value)) => values.push(value),
                Ok(other) => {
                    if let Some(value) = super::walker::indexable_probe_value(&other) {
                        others.push(vec![value]);
                    }
                }
                // The per-row path reports the error with its usual context.
                Err(_) => return Ok(()),
            }
        }
        values.sort_unstable();
        values.dedup();
        writer
            .prime_unique_string_keys(&label, &property, &values)
            .await
            .map_err(ExecError::from)?;
        if !others.is_empty() {
            others.dedup();
            writer
                .prime_unique_keys(&label, std::slice::from_ref(&property), &others)
                .await
                .map_err(ExecError::from)?;
        }
    }
    Ok(())
}

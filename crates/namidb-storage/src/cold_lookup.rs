//! Concurrent sidecar probes for single-value property lookups.
//!
//! `lookup_node_by_property` (a unique key) and `lookup_nodes_by_property`
//! (an equality key) probe one sidecar per in-scope node SST and then
//! confirm each candidate id against the snapshot. Each probe is a few
//! dependent object-store reads (paged header, then the page holding the
//! key) when the sidecar is cold, and they used to run one SST after
//! another: a label spread over N SSTs paid about 2N round trips before its
//! first row. The probes are independent, so they run up to
//! [`crate::cold_path::lookup_probe_fanout`] at a time, and the outcomes are
//! consumed in SST order: the first sidecar that cannot serve ends the walk
//! exactly where the serial loop ended it (the caller then takes its exact
//! scan), and a hard error surfaces only if every sidecar before it served.
//! The confirmations run the same way, in candidate order.
//!
//! The fan-out narrows under CPU pressure like the other read fan-outs.
//! `NAMIDB_LOOKUP_PROBE_FANOUT=1` restores the 3.5.5 one-at-a-time loops.

use futures::StreamExt as _;
use namidb_core::id::NodeId;
use namidb_core::Value;
use uuid::Uuid;

use super::{
    equality_sidecar_key, optional_accelerator_fallback, EqualityIndexDescriptor, NodeView,
    Snapshot, StringPropertySidecar,
};
use crate::error::Result;

/// [`crate::cold_path::lookup_probe_fanout`], narrowed under CPU pressure
/// like the other read fan-outs (`crate::load::scaled_fanout`).
fn probe_fanout() -> usize {
    crate::load::scaled_fanout(crate::cold_path::lookup_probe_fanout()).max(1)
}

impl Snapshot<'_> {
    /// Every id the string `sidecars` list under `value`, in sidecar order;
    /// `None` as soon as one sidecar (in that order) is unavailable, which
    /// sends the caller to its exact label scan.
    pub(super) async fn probe_string_sidecars_for_value(
        &self,
        sidecars: &[StringPropertySidecar<'_>],
        value: &str,
    ) -> Result<Option<Vec<NodeId>>> {
        let fanout = probe_fanout();
        if sidecars.len() > 1 {
            crate::cold_path::note_lookup_probes(fanout > 1);
        }
        // Collected eagerly: no borrowing closure in the stream type (see
        // `search_lsm_read::probe_winners`).
        let probes = sidecars
            .iter()
            .map(|sidecar| self.probe_string_sidecar_for_value(sidecar, value))
            .collect::<Vec<_>>();
        let mut probed = futures::stream::iter(probes).buffered(fanout.max(1));
        let mut ids = Vec::new();
        while let Some(outcome) = probed.next().await {
            match outcome? {
                Some(found) => ids.extend(found),
                None => return Ok(None),
            }
        }
        Ok(Some(ids))
    }

    async fn probe_string_sidecar_for_value(
        &self,
        sidecar: &StringPropertySidecar<'_>,
        value: &str,
    ) -> Result<Option<Vec<NodeId>>> {
        match sidecar {
            StringPropertySidecar::Unique(sidecar_desc) => {
                let absolute = format!(
                    "{}/{}",
                    self.paths.namespace_prefix().as_ref(),
                    sidecar_desc.path
                );
                let map = match self
                    .probe_unique_property_sidecar(sidecar_desc, &absolute, &[value.to_string()])
                    .await
                {
                    Ok(map) => map,
                    Err(error) if optional_accelerator_fallback(&error) => {
                        tracing::warn!(
                            path = %sidecar_desc.path,
                            error = %error,
                            "unique property accelerator unavailable; falling back to exact label scan"
                        );
                        return Ok(None);
                    }
                    Err(error) => return Err(error),
                };
                Ok(Some(
                    map.get(value)
                        .map(|id_bytes| NodeId::from_uuid(Uuid::from_bytes(*id_bytes)))
                        .into_iter()
                        .collect(),
                ))
            }
            StringPropertySidecar::Equality(sidecar_desc) => {
                self.probe_equality_sidecar_for_value(sidecar_desc, value, "exact label scan")
                    .await
            }
        }
    }

    /// The ids one equality sidecar lists under the string `value`; `None`
    /// when the sidecar is unavailable (logged, the caller falls back).
    async fn probe_equality_sidecar_for_value(
        &self,
        sidecar_desc: &EqualityIndexDescriptor,
        value: &str,
        fallback: &str,
    ) -> Result<Option<Vec<NodeId>>> {
        let absolute = format!(
            "{}/{}",
            self.paths.namespace_prefix().as_ref(),
            sidecar_desc.path
        );
        let probe = equality_sidecar_key(sidecar_desc.key_encoding, &Value::Str(value.to_string()))
            .expect("String values are supported by every equality encoding");
        let map = match self
            .probe_equality_property_sidecar(sidecar_desc, &absolute, std::slice::from_ref(&probe))
            .await
        {
            Ok(map) => map,
            Err(error) if optional_accelerator_fallback(&error) => {
                tracing::warn!(
                    path = %sidecar_desc.path,
                    error = %error,
                    "equality property accelerator unavailable; falling back to {fallback}"
                );
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        Ok(Some(
            map.get(&probe)
                .map(|ids| {
                    ids.iter()
                        .map(|id| NodeId::from_uuid(Uuid::from_bytes(*id)))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default(),
        ))
    }

    /// [`Self::probe_string_sidecars_for_value`] over equality sidecars only
    /// (`lookup_nodes_by_property`).
    pub(super) async fn probe_equality_sidecars_for_value(
        &self,
        sidecars: &[&EqualityIndexDescriptor],
        value: &str,
    ) -> Result<Option<Vec<NodeId>>> {
        let fanout = probe_fanout();
        if sidecars.len() > 1 {
            crate::cold_path::note_lookup_probes(fanout > 1);
        }
        let probes = sidecars
            .iter()
            .map(|sidecar| {
                self.probe_equality_sidecar_for_value(sidecar, value, "exact label scan")
            })
            .collect::<Vec<_>>();
        let mut probed = futures::stream::iter(probes).buffered(fanout.max(1));
        let mut ids = Vec::new();
        while let Some(outcome) = probed.next().await {
            match outcome? {
                Some(found) => ids.extend(found),
                None => return Ok(None),
            }
        }
        Ok(Some(ids))
    }

    /// Batch form of [`Self::probe_string_sidecars_for_value`]: for each
    /// sidecar, in sidecar order, the `(value, ids)` it lists for `values`
    /// (each distinct value probed once per sidecar); `None` as soon as one
    /// sidecar in that order is unavailable (logged with `fallback`).
    pub(super) async fn probe_string_sidecars_for_values(
        &self,
        sidecars: &[StringPropertySidecar<'_>],
        values: &[String],
        fallback: &str,
    ) -> Result<Option<Vec<Vec<(String, Vec<NodeId>)>>>> {
        let fanout = probe_fanout();
        if sidecars.len() > 1 {
            crate::cold_path::note_lookup_probes(fanout > 1);
        }
        let probes = sidecars
            .iter()
            .map(|sidecar| self.probe_string_sidecar_for_values(sidecar, values, fallback))
            .collect::<Vec<_>>();
        let mut probed = futures::stream::iter(probes).buffered(fanout.max(1));
        let mut per_sidecar = Vec::with_capacity(sidecars.len());
        while let Some(outcome) = probed.next().await {
            match outcome? {
                Some(found) => per_sidecar.push(found),
                None => return Ok(None),
            }
        }
        Ok(Some(per_sidecar))
    }

    async fn probe_string_sidecar_for_values(
        &self,
        sidecar: &StringPropertySidecar<'_>,
        values: &[String],
        fallback: &str,
    ) -> Result<Option<Vec<(String, Vec<NodeId>)>>> {
        match sidecar {
            StringPropertySidecar::Unique(sidecar) => {
                let absolute = format!(
                    "{}/{}",
                    self.paths.namespace_prefix().as_ref(),
                    sidecar.path
                );
                let index = match self
                    .probe_unique_property_sidecar(sidecar, &absolute, values)
                    .await
                {
                    Ok(index) => index,
                    Err(error) if optional_accelerator_fallback(&error) => {
                        tracing::warn!(
                            path = %sidecar.path,
                            error = %error,
                            "unique property accelerator unavailable; falling back to {fallback}"
                        );
                        return Ok(None);
                    }
                    Err(error) => return Err(error),
                };
                Ok(Some(
                    values
                        .iter()
                        .filter_map(|value| {
                            index.get(value).map(|id| {
                                (
                                    value.clone(),
                                    vec![NodeId::from_uuid(Uuid::from_bytes(*id))],
                                )
                            })
                        })
                        .collect(),
                ))
            }
            StringPropertySidecar::Equality(sidecar) => {
                let absolute = format!(
                    "{}/{}",
                    self.paths.namespace_prefix().as_ref(),
                    sidecar.path
                );
                let probes: Vec<String> = values
                    .iter()
                    .map(|value| {
                        equality_sidecar_key(sidecar.key_encoding, &Value::Str(value.clone()))
                            .expect("String sidecar compatibility checked during coverage")
                    })
                    .collect();
                let index = match self
                    .probe_equality_property_sidecar(sidecar, &absolute, &probes)
                    .await
                {
                    Ok(index) => index,
                    Err(error) if optional_accelerator_fallback(&error) => {
                        tracing::warn!(
                            path = %sidecar.path,
                            error = %error,
                            "equality property accelerator unavailable; falling back to {fallback}"
                        );
                        return Ok(None);
                    }
                    Err(error) => return Err(error),
                };
                Ok(Some(
                    values
                        .iter()
                        .zip(&probes)
                        .filter_map(|(value, probe)| {
                            index.get(probe).map(|ids| {
                                (
                                    value.clone(),
                                    ids.iter()
                                        .map(|id| NodeId::from_uuid(Uuid::from_bytes(*id)))
                                        .collect(),
                                )
                            })
                        })
                        .collect(),
                ))
            }
        }
    }

    /// `lookup_node` of every candidate, in candidate order, up to
    /// [`crate::cold_path::lookup_probe_fanout`] in flight. The first error
    /// in that order is returned.
    pub(super) async fn lookup_candidates_in_order(
        &self,
        label: &str,
        candidates: impl IntoIterator<Item = NodeId>,
    ) -> Result<Vec<Option<NodeView>>> {
        let fanout = probe_fanout();
        let lookups = candidates
            .into_iter()
            .map(|id| self.lookup_node(label, id))
            .collect::<Vec<_>>();
        let mut looked = futures::stream::iter(lookups).buffered(fanout.max(1));
        let mut views = Vec::new();
        while let Some(view) = looked.next().await {
            views.push(view?);
        }
        Ok(views)
    }
}

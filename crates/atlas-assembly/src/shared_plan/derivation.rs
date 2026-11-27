//! Explicit derivation validation and execution.
//!
//! A derivation is a declared, audited sub-plan: the source cell is looked up
//! in the cache, the four gates are rechecked, and only read-only deterministic
//! operations that are actually available may run inside it. Any rejection is
//! surfaced as a string and never becomes a cache hit.

use super::cache::CacheManifest;
use super::{ordering, run_plan_internal, SCHEMA_SHARED_PLAN};
use crate::{Catalog, TypedValue};
use atlas_assembly_contract::shared_plan::{
    subsumption_gates, subsumption_violations, DerivationRecord, SharedDerivation, SharedNode,
};
use atlas_store::Store;
use serde_json::Value;
use std::collections::BTreeMap;

/// One successful derived hit, ready to be recorded on a step.
pub(crate) struct DerivedHit {
    pub(crate) record: DerivationRecord,
    pub(crate) value: TypedValue,
    pub(crate) provenance: Value,
}

/// Try every explicitly declared derivation for one node.
///
/// Returns the first sound hit, or every rejection reason. The caller must
/// fall through to normal evaluation when all derivations are rejected; it
/// must never present the rejection as a cache hit.
pub(crate) fn try_derivations(
    catalog: &Catalog,
    store: Option<&Store>,
    derivations: &[SharedDerivation],
    node: &SharedNode,
    request: &atlas_assembly_contract::shared_plan::SemanticIdentity,
    cache: &CacheManifest,
) -> Result<DerivedHit, Vec<String>> {
    let mut rejections = Vec::new();
    for derivation in derivations.iter().filter(|item| item.target == node.id) {
        match run_derivation(catalog, store, derivation, node, request, cache) {
            Ok(hit) => return Ok(hit),
            Err(reason) => rejections.push(reason),
        }
    }
    Err(rejections)
}

/// Validate one derivation and execute it.
///
/// Every rejection is a string safe to surface in the step result; nothing is
/// approximated or silently downgraded.
fn run_derivation(
    catalog: &Catalog,
    store: Option<&Store>,
    derivation: &SharedDerivation,
    node: &SharedNode,
    request: &atlas_assembly_contract::shared_plan::SemanticIdentity,
    cache: &CacheManifest,
) -> Result<DerivedHit, String> {
    let Some(entry) = cache.entries.get(&derivation.source_key) else {
        return Err(format!(
            "derivation source key `{}` is absent from the cache",
            derivation.source_key
        ));
    };
    if entry.value.schema != derivation.source_schema {
        return Err(format!(
            "derivation source key `{}` holds {}, declared {}",
            derivation.source_key, entry.value.schema, derivation.source_schema
        ));
    }
    let violations = subsumption_violations(
        &derivation.source_semantic,
        request,
        &derivation.conditioned,
        &derivation.normalization,
    );
    if !violations.is_empty() {
        return Err(format!("subsumption rejected: {}", violations.join("; ")));
    }
    for key in &derivation.conditioned {
        if !derivation.source_semantic.condition.contains_key(key)
            && !request.condition.contains_key(key)
        {
            return Err(format!(
                "conditioned key `{key}` appears in neither semantic identity"
            ));
        }
    }
    if derivation.plan.schema != SCHEMA_SHARED_PLAN {
        return Err(format!(
            "derivation plan has schema `{}`, expected {SCHEMA_SHARED_PLAN}",
            derivation.plan.schema
        ));
    }
    if derivation.plan.roots.is_empty() {
        return Err("derivation plan has no roots".into());
    }
    ordering(&derivation.plan, &derivation.plan.roots)
        .map_err(|error| format!("derivation plan is not a legal demand graph: {error}"))?;
    let by_id: BTreeMap<&str, &SharedNode> = derivation
        .plan
        .nodes
        .iter()
        .map(|plan_node| (plan_node.id.as_str(), plan_node))
        .collect();
    for root in &derivation.plan.roots {
        let root_node = by_id
            .get(root.as_str())
            .ok_or_else(|| format!("derivation root `{root}` is not a node"))?;
        if root_node.output_schema != node.output_schema {
            return Err(format!(
                "derivation root `{root}` produces {}, request expects {}",
                root_node.output_schema, node.output_schema
            ));
        }
    }
    let Some(declared) = derivation.plan.globals.get(&derivation.source_global) else {
        return Err(format!(
            "derivation plan has no global `{}` for the source value",
            derivation.source_global
        ));
    };
    if declared.schema != derivation.source_schema {
        return Err(format!(
            "derivation global `{}` declares {}, source is {}",
            derivation.source_global, declared.schema, derivation.source_schema
        ));
    }
    let mut l2_nodes = Vec::new();
    for plan_node in &derivation.plan.nodes {
        if plan_node.effect != "read" {
            return Err(format!(
                "derivation node `{}` is not @effect=read",
                plan_node.id
            ));
        }
        let Some(operation) = catalog.operation(&plan_node.operation) else {
            return Err(format!(
                "derivation node `{}` invokes unknown operation `{}`",
                plan_node.id, plan_node.operation
            ));
        };
        if !operation.read_only || !operation.deterministic {
            return Err(format!(
                "derivation node `{}` invokes `{}` which is not read-only and deterministic",
                plan_node.id, plan_node.operation
            ));
        }
        if operation.availability != atlas_assembly_contract::Availability::Ready {
            return Err(format!(
                "derivation node `{}` invokes `{}` whose implementation is unavailable; L1 needs return to measurement",
                plan_node.id, plan_node.operation
            ));
        }
        l2_nodes.push(plan_node.id.clone());
    }
    for id in &derivation.normalization {
        let normalization = by_id
            .get(id.as_str())
            .ok_or_else(|| format!("normalization node `{id}` is not in the derivation plan"))?;
        if normalization.output_schema != node.output_schema {
            return Err(format!(
                "normalization node `{id}` produces {}, request expects {}",
                normalization.output_schema, node.output_schema
            ));
        }
    }
    let overrides = BTreeMap::from([(derivation.source_global.clone(), entry.value.clone())]);
    let result = run_plan_internal(
        catalog,
        store,
        &derivation.plan,
        &derivation.plan.roots,
        None,
        None,
        None,
        &overrides,
        false,
    )?;
    if !result.complete {
        return Err("derivation plan did not reach all roots".into());
    }
    let Some(root) = derivation.plan.roots.first() else {
        return Err("derivation plan has no roots".into());
    };
    let value = result
        .steps
        .get(root)
        .and_then(|step| step.output.clone())
        .ok_or_else(|| format!("derivation root `{root}` produced no value"))?;
    if value.schema != node.output_schema {
        return Err(format!(
            "derivation root `{root}` returned {}, request expects {}",
            value.schema, node.output_schema
        ));
    }
    let record = DerivationRecord {
        source_key: derivation.source_key.clone(),
        source_schema: derivation.source_schema.clone(),
        source_semantic: derivation.source_semantic.clone(),
        request_semantic: request.clone(),
        plan: derivation.plan.clone(),
        source_global: derivation.source_global.clone(),
        conditioned: derivation.conditioned.clone(),
        normalization: derivation.normalization.clone(),
        gates: subsumption_gates(
            &derivation.source_semantic,
            request,
            &derivation.conditioned,
            &derivation.normalization,
        ),
        l2_nodes,
    };
    let provenance = serde_json::json!({
        "kind": "derived",
        "source_key": derivation.source_key,
        "source_provenance": entry.provenance,
        "plan_id": derivation.plan.id,
        "steps": result.steps,
    });
    Ok(DerivedHit {
        record,
        value,
        provenance,
    })
}

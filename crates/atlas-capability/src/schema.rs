//! `atlas.capability_*` 的 JSON Schema 生成。

use schemars::schema_for;
use serde_json::Value;

use crate::{
    ArtifactRef, BackendResolution, BackendRouteRequest, BasisCostFace, BasisCostRequest,
    BasisCostSelectRequest, BasisCostSelection, CapabilityAudit, CapabilityClosure,
    CapabilityClosureRequest, CapabilityContract, CapabilityDiscovery, CapabilityExplanation,
    CapabilityPlan, CapabilityRequest, CapabilityRoute, ConsumptionGraph, CrystallizeRequest,
    ExecutabilityMap, HypothesizeRequest, MeasurementBasis, MeasurementBasisRequest, PlanCache,
    PlanCrystal, PlanIndex, PlanReceipt, ReceiptCollection, ReceiptCollectionRequest,
    SemanticHypothesis, SCHEMA_ARTIFACT_REF, SCHEMA_BACKEND_RESOLUTION,
    SCHEMA_BACKEND_ROUTE_REQUEST, SCHEMA_BASIS_COST_FACE, SCHEMA_BASIS_COST_REQUEST,
    SCHEMA_BASIS_COST_SELECTION, SCHEMA_BASIS_COST_SELECT_REQUEST, SCHEMA_CAPABILITY_AUDIT,
    SCHEMA_CAPABILITY_CLOSURE, SCHEMA_CAPABILITY_DISCOVERY, SCHEMA_CAPABILITY_PLAN,
    SCHEMA_CLOSURE_REQUEST, SCHEMA_CONSUMPTION_GRAPH, SCHEMA_CONTRACT, SCHEMA_CRYSTALLIZE_REQUEST,
    SCHEMA_EXECUTABILITY_MAP, SCHEMA_EXPLANATION, SCHEMA_HYPOTHESIZE_REQUEST,
    SCHEMA_MEASUREMENT_BASIS, SCHEMA_MEASUREMENT_BASIS_REQUEST, SCHEMA_PLAN_CACHE,
    SCHEMA_PLAN_CRYSTAL, SCHEMA_PLAN_INDEX, SCHEMA_PLAN_RECEIPT, SCHEMA_RECEIPT_COLLECTION,
    SCHEMA_RECEIPT_COLLECTION_REQUEST, SCHEMA_REQUEST, SCHEMA_ROUTE, SCHEMA_SEMANTIC_HYPOTHESIS,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Schema ID for the Worker/capability research archive catalog.
pub const SCHEMA_RESEARCH_ARCHIVE: &str = "atlas.research_archive/1";

/// Indexed research archive catalog produced by `archive_catalog` and consumed by `capability artifacts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResearchArchiveCatalog {
    /// Contract schema ID (`atlas.research_archive/1`).
    pub schema: String,
    /// Work root scanned for tasks, receipts, and NDJSON bundles.
    #[serde(default)]
    pub work: String,
    /// Optional content-addressed store root.
    #[serde(default)]
    pub store: Option<String>,
    /// Indexed collections / tasks / artifacts.
    #[serde(default)]
    pub collections: Vec<Value>,
    /// Additional archive summary fields.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// 可导出的 capability 契约 kind。
pub const SCHEMA_KINDS: [&str; 32] = [
    "artifact_ref",
    "research_archive",
    "cooperation_request", "cooperation_report",
    "capability_contract",
    "capability_request",
    "capability_route",
    "capability_explanation",
    "capability_plan",
    "capability_discovery",
    "capability_audit",
    "measurement_basis_request",
    "measurement_basis",
    "capability_closure_request",
    "capability_closure",
    "shared_plan_receipt",
    "plan_crystal_request",
    "plan_crystal",
    "capability_backend_request",
    "backend_resolution",
    "executability_map",
    "plan_cache",
    "plan_index",
    "semantic_hypothesis",
    "hypothesize_request",
    "basis_cost_face",
    "basis_cost_request",
    "receipt_collection",
    "receipt_collection_request",
    "basis_cost_selection",
    "basis_cost_select_request",
    "consumption_graph",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 32] = [
    ("artifact_ref", SCHEMA_ARTIFACT_REF),
    ("research_archive", SCHEMA_RESEARCH_ARCHIVE),
    ("cooperation_request", crate::cooperation::SCHEMA_COOPERATION_REQUEST),
    ("cooperation_report", crate::cooperation::SCHEMA_COOPERATION_REPORT),
    ("capability_contract", SCHEMA_CONTRACT),
    ("capability_request", SCHEMA_REQUEST),
    ("capability_route", SCHEMA_ROUTE),
    ("capability_explanation", SCHEMA_EXPLANATION),
    ("capability_plan", SCHEMA_CAPABILITY_PLAN),
    ("capability_discovery", SCHEMA_CAPABILITY_DISCOVERY),
    ("capability_audit", SCHEMA_CAPABILITY_AUDIT),
    (
        "measurement_basis_request",
        SCHEMA_MEASUREMENT_BASIS_REQUEST,
    ),
    ("measurement_basis", SCHEMA_MEASUREMENT_BASIS),
    ("capability_closure_request", SCHEMA_CLOSURE_REQUEST),
    ("capability_closure", SCHEMA_CAPABILITY_CLOSURE),
    ("shared_plan_receipt", SCHEMA_PLAN_RECEIPT),
    ("plan_crystal_request", SCHEMA_CRYSTALLIZE_REQUEST),
    ("plan_crystal", SCHEMA_PLAN_CRYSTAL),
    ("capability_backend_request", SCHEMA_BACKEND_ROUTE_REQUEST),
    ("backend_resolution", SCHEMA_BACKEND_RESOLUTION),
    ("executability_map", SCHEMA_EXECUTABILITY_MAP),
    ("plan_cache", SCHEMA_PLAN_CACHE),
    ("plan_index", SCHEMA_PLAN_INDEX),
    ("semantic_hypothesis", SCHEMA_SEMANTIC_HYPOTHESIS),
    ("hypothesize_request", SCHEMA_HYPOTHESIZE_REQUEST),
    ("basis_cost_face", SCHEMA_BASIS_COST_FACE),
    ("basis_cost_request", SCHEMA_BASIS_COST_REQUEST),
    ("receipt_collection", SCHEMA_RECEIPT_COLLECTION),
    (
        "receipt_collection_request",
        SCHEMA_RECEIPT_COLLECTION_REQUEST,
    ),
    ("basis_cost_selection", SCHEMA_BASIS_COST_SELECTION),
    (
        "basis_cost_select_request",
        SCHEMA_BASIS_COST_SELECT_REQUEST,
    ),
    ("consumption_graph", SCHEMA_CONSUMPTION_GRAPH),
];

/// 由产物里的 `schema` 标识反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "artifact_ref" => serde_json::to_value(schema_for!(ArtifactRef)).ok(),
        "research_archive" => serde_json::to_value(schema_for!(ResearchArchiveCatalog)).ok(),
        "cooperation_request" => serde_json::to_value(schema_for!(crate::cooperation::CooperationRequest)).ok(),
        "cooperation_report" => serde_json::to_value(schema_for!(crate::cooperation::CooperationReport)).ok(),
        "capability_contract" => serde_json::to_value(schema_for!(CapabilityContract)).ok(),
        "capability_request" => serde_json::to_value(schema_for!(CapabilityRequest)).ok(),
        "capability_route" => serde_json::to_value(schema_for!(CapabilityRoute)).ok(),
        "capability_explanation" => serde_json::to_value(schema_for!(CapabilityExplanation)).ok(),
        "capability_plan" => serde_json::to_value(schema_for!(CapabilityPlan)).ok(),
        "capability_discovery" => serde_json::to_value(schema_for!(CapabilityDiscovery)).ok(),
        "capability_audit" => serde_json::to_value(schema_for!(CapabilityAudit)).ok(),
        "measurement_basis_request" => {
            serde_json::to_value(schema_for!(MeasurementBasisRequest)).ok()
        }
        "measurement_basis" => serde_json::to_value(schema_for!(MeasurementBasis)).ok(),
        "capability_closure_request" => {
            serde_json::to_value(schema_for!(CapabilityClosureRequest)).ok()
        }
        "capability_closure" => serde_json::to_value(schema_for!(CapabilityClosure)).ok(),
        "shared_plan_receipt" => serde_json::to_value(schema_for!(PlanReceipt)).ok(),
        "plan_crystal_request" => serde_json::to_value(schema_for!(CrystallizeRequest)).ok(),
        "plan_crystal" => serde_json::to_value(schema_for!(PlanCrystal)).ok(),
        "capability_backend_request" => {
            serde_json::to_value(schema_for!(BackendRouteRequest)).ok()
        }
        "backend_resolution" => serde_json::to_value(schema_for!(BackendResolution)).ok(),
        "executability_map" => serde_json::to_value(schema_for!(ExecutabilityMap)).ok(),
        "plan_cache" => serde_json::to_value(schema_for!(PlanCache)).ok(),
        "plan_index" => serde_json::to_value(schema_for!(PlanIndex)).ok(),
        "semantic_hypothesis" => serde_json::to_value(schema_for!(SemanticHypothesis)).ok(),
        "hypothesize_request" => serde_json::to_value(schema_for!(HypothesizeRequest)).ok(),
        "basis_cost_face" => serde_json::to_value(schema_for!(BasisCostFace)).ok(),
        "basis_cost_request" => serde_json::to_value(schema_for!(BasisCostRequest)).ok(),
        "receipt_collection" => serde_json::to_value(schema_for!(ReceiptCollection)).ok(),
        "receipt_collection_request" => {
            serde_json::to_value(schema_for!(ReceiptCollectionRequest)).ok()
        }
        "basis_cost_selection" => serde_json::to_value(schema_for!(BasisCostSelection)).ok(),
        "basis_cost_select_request" => {
            serde_json::to_value(schema_for!(BasisCostSelectRequest)).ok()
        }
        "consumption_graph" => serde_json::to_value(schema_for!(ConsumptionGraph)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
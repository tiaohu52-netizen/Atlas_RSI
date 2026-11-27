//! 模型空间契约的 JSON Schema 生成。
//!
//! 唯一源头是 Rust 类型；`atlas schema --kind model_space` 只负责落盘。
//! 开放词表在 schema 里是 `string`，不把 Atlas 的已知集合写成封闭世界。

use schemars::schema_for;
use serde_json::Value;

use crate::diagnose::SpaceDiagnosis;
use crate::geometry::{
    InterventionGeometry, InterventionPlan, MechanismCandidate, RegionUnit,
    SCHEMA_INTERVENTION_GEOMETRY, SCHEMA_INTERVENTION_PLAN, SCHEMA_MECHANISM_CANDIDATE,
    SCHEMA_REGION_UNIT,
};
use crate::response::{
    ResponseBatch, ResponseContrastReport, ResponseExpectations, ResponsePrompts,
    ResponseReconciliation, ResponseRun, SCHEMA_RESPONSE, SCHEMA_RESPONSE_CONTRAST,
    SCHEMA_RESPONSE_EXPECTATIONS, SCHEMA_RESPONSE_PROMPTS, SCHEMA_RESPONSE_RECONCILIATION,
    SCHEMA_RESPONSE_RUN,
};
use crate::{ModelSpace, UnitDecl, SCHEMA_MODEL_SPACE, SCHEMA_SPACE_DIAGNOSIS, SCHEMA_UNIT};

/// 可导出的空间契约 kind。
pub const SCHEMA_KINDS: [&str; 13] = [
    "model_space",
    "space_diagnosis",
    "response",
    "response_run",
    "response_expectations",
    "response_reconciliation",
    "response_prompts",
    "response_contrast",
    "intervention_geometry",
    "intervention_plan",
    "region_unit",
    "mechanism_candidate",
    "unit",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 13] = [
    ("model_space", SCHEMA_MODEL_SPACE),
    ("space_diagnosis", SCHEMA_SPACE_DIAGNOSIS),
    ("response", SCHEMA_RESPONSE),
    ("response_run", SCHEMA_RESPONSE_RUN),
    ("response_expectations", SCHEMA_RESPONSE_EXPECTATIONS),
    ("response_reconciliation", SCHEMA_RESPONSE_RECONCILIATION),
    ("response_prompts", SCHEMA_RESPONSE_PROMPTS),
    ("response_contrast", SCHEMA_RESPONSE_CONTRAST),
    ("intervention_geometry", SCHEMA_INTERVENTION_GEOMETRY),
    ("intervention_plan", SCHEMA_INTERVENTION_PLAN),
    ("region_unit", SCHEMA_REGION_UNIT),
    ("mechanism_candidate", SCHEMA_MECHANISM_CANDIDATE),
    ("unit", SCHEMA_UNIT),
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
        "model_space" => serde_json::to_value(schema_for!(ModelSpace)).ok(),
        "space_diagnosis" => serde_json::to_value(schema_for!(SpaceDiagnosis)).ok(),
        "response" => serde_json::to_value(schema_for!(ResponseBatch)).ok(),
        "response_run" => serde_json::to_value(schema_for!(ResponseRun)).ok(),
        "response_expectations" => serde_json::to_value(schema_for!(ResponseExpectations)).ok(),
        "response_reconciliation" => serde_json::to_value(schema_for!(ResponseReconciliation)).ok(),
        "response_prompts" => serde_json::to_value(schema_for!(ResponsePrompts)).ok(),
        "response_contrast" => serde_json::to_value(schema_for!(ResponseContrastReport)).ok(),
        "intervention_geometry" => serde_json::to_value(schema_for!(InterventionGeometry)).ok(),
        "intervention_plan" => serde_json::to_value(schema_for!(InterventionPlan)).ok(),
        "region_unit" => serde_json::to_value(schema_for!(RegionUnit)).ok(),
        "mechanism_candidate" => serde_json::to_value(schema_for!(MechanismCandidate)).ok(),
        "unit" => serde_json::to_value(schema_for!(UnitDecl)).ok(),
        _ => None,
    }
}

/// 落盘文件名（schema 的唯一出口之一）。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;

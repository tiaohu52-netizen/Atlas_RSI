//! 实现等价性契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 五份 kind 都由本 crate 的真实类型生成。与 K6 裁决一致：两份声明对象（L0）
//! 与两份读数产物（L1/L2/L3）+ 一份覆盖请求端口。

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

use crate::equivalence::{
    ConditionManifest, CoverageRequest, DivergenceMeasurement, ImplementationEquivalence,
    MetamorphicCoverage,
};
use crate::{
    SCHEMA_CONDITION_MANIFEST, SCHEMA_COVERAGE_REQUEST, SCHEMA_DIVERGENCE_MEASUREMENT,
    SCHEMA_IMPLEMENTATION_EQUIVALENCE, SCHEMA_METAMORPHIC_COVERAGE,
};

/// Observed affine representation declaration (`atlas.affine_representation/1`).
pub const SCHEMA_AFFINE_REPRESENTATION: &str = "atlas.affine_representation/1";
/// Rational linear-system equivalence comparison (`atlas.linear_equivalence/1`).
pub const SCHEMA_LINEAR_EQUIVALENCE: &str = "atlas.linear_equivalence/1";
/// Certified continuous DAG / affine / regional equivalence report (`atlas.continuous_equivalence_report/1`).
pub const SCHEMA_CONTINUOUS_EQUIVALENCE_REPORT: &str = "atlas.continuous_equivalence_report/1";
/// Unified symbolic specimen operator / bridge / language / oracle report (`atlas.specimen_operator_report/1`).
pub const SCHEMA_SPECIMEN_OPERATOR_REPORT: &str = "atlas.specimen_operator_report/1";

/// Rational linear-system equivalence comparison report (`atlas.linear_equivalence/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LinearEquivalenceReport {
    /// Contract schema ID (`atlas.linear_equivalence/1`).
    pub schema: String,
    /// Equivalence status and witness payload.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Observed affine linear-state representation extracted from model interventions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AffineRepresentation {
    /// Contract schema ID (`atlas.affine_representation/1`).
    pub schema: String,
    /// Number of forward calls executed.
    #[serde(default)]
    pub forward_calls: u64,
    /// Extracted affine matrices and coordinates.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Certified continuous nonlinear equivalence / affine enclosure / regional attribution report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContinuousEquivalenceReport {
    /// Contract schema ID (`atlas.continuous_equivalence_report/1`).
    pub schema: String,
    /// Executed continuous lab action (e.g. `capture`, `evaluate_iv`, `certify_region`, `regional_attribution`).
    #[serde(default)]
    pub action: String,
    /// Verification status (`certified`, `ready`, `undetermined`, `divergent`).
    #[serde(default)]
    pub status: String,
    /// Epistemic precision tier (`P0`..`P4`, typically `P1` for affine certification).
    #[serde(default)]
    pub precision: String,
    /// Provenance and optional native `ArtifactRef` bindings.
    #[serde(default)]
    pub provenance: Value,
    /// Action-specific certified intervals, constants, or regional attribution data.
    #[serde(flatten)]
    pub payload: BTreeMap<String, Value>,
}

/// Unified symbolic specimen laboratory report (`atlas.specimen_operator_report/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpecimenOperatorReport {
    /// Contract schema ID (`atlas.specimen_operator_report/1`).
    pub schema: String,
    /// Laboratory operator family (`operator`, `polynomial_operator`, `oracle`, `bridge`, `language`, `epistemic`).
    #[serde(default)]
    pub family: String,
    /// Executed action or mode.
    #[serde(default)]
    pub action: String,
    /// Verdict / execution status (`transportable`, `ready`, `not_admissible`, `different`, `budget_exceeded`).
    #[serde(default)]
    pub status: String,
    /// Epistemic precision tier (`P0`..`P4`).
    #[serde(default)]
    pub precision: String,
    /// Detailed certificate, counterexample, or language output.
    #[serde(flatten)]
    pub payload: BTreeMap<String, Value>,
}

/// 可导出的等价性契约 kind。
pub const SCHEMA_KINDS: [&str; 9] = [
    "implementation_equivalence",
    "condition_manifest",
    "divergence_measurement",
    "metamorphic_coverage_request",
    "metamorphic_coverage",
    "affine_representation",
    "linear_equivalence",
    "continuous_equivalence_report",
    "specimen_operator_report",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 9] = [
    (
        "implementation_equivalence",
        SCHEMA_IMPLEMENTATION_EQUIVALENCE,
    ),
    ("condition_manifest", SCHEMA_CONDITION_MANIFEST),
    ("divergence_measurement", SCHEMA_DIVERGENCE_MEASUREMENT),
    (
        "metamorphic_coverage_request",
        SCHEMA_COVERAGE_REQUEST,
    ),
    ("metamorphic_coverage", SCHEMA_METAMORPHIC_COVERAGE),
    ("affine_representation", SCHEMA_AFFINE_REPRESENTATION),
    ("linear_equivalence", SCHEMA_LINEAR_EQUIVALENCE),
    (
        "continuous_equivalence_report",
        SCHEMA_CONTINUOUS_EQUIVALENCE_REPORT,
    ),
    ("specimen_operator_report", SCHEMA_SPECIMEN_OPERATOR_REPORT),
];

/// 由 schema id 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "implementation_equivalence" => schema_for!(ImplementationEquivalence),
        "condition_manifest" => schema_for!(ConditionManifest),
        "divergence_measurement" => schema_for!(DivergenceMeasurement),
        "metamorphic_coverage_request" => schema_for!(CoverageRequest),
        "metamorphic_coverage" => schema_for!(MetamorphicCoverage),
        "affine_representation" => schema_for!(AffineRepresentation),
        "linear_equivalence" => schema_for!(LinearEquivalenceReport),
        "continuous_equivalence_report" => schema_for!(ContinuousEquivalenceReport),
        "specimen_operator_report" => schema_for!(SpecimenOperatorReport),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("equivalence schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;

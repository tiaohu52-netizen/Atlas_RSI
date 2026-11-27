//! 铸造厂契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 四份 kind 全部由本 crate 的真实类型生成：规格、种植真值、回收报告、跑批分类报告。

use schemars::schema_for;
use serde_json::Value;

use crate::{
    AxisTwins, CalibrationRequest, CastReport, EmergentValidationReport, FoundryReport, FuzzReport,
    Identifiability, JudgeCalibration, KillrateReport, KillrateRequest, KillrateSummary,
    KillrateSummaryRequest, ModelSpec, PlantedTruth, RuleKillrateRequest, SubstitutionCertificate,
    SubstitutionRequest,
    ValidationReport, SCHEMA_CAST_REPORT, SCHEMA_DECLARE_VALIDATION, SCHEMA_EMERGENT_VALIDATION,
    SCHEMA_FOUNDRY_AXIS_TWINS, SCHEMA_FOUNDRY_REPORT, SCHEMA_FUZZ_REPORT, SCHEMA_IDENTIFIABILITY,
    SCHEMA_JUDGE_CALIBRATION, SCHEMA_JUDGE_CALIBRATION_REQUEST, SCHEMA_KILLRATE,
    SCHEMA_KILLRATE_REQUEST, SCHEMA_KILLRATE_SUMMARY, SCHEMA_KILLRATE_SUMMARY_REQUEST,
    SCHEMA_MATH_VALIDATION, SCHEMA_MODEL_SPEC, SCHEMA_PLANTED_TRUTH,
    SCHEMA_RULE_KILLRATE_REQUEST, SCHEMA_SUBSTITUTION_CERTIFICATE, SCHEMA_SUBSTITUTION_REQUEST,
};

/// 可导出的铸造厂契约 kind。
pub const SCHEMA_KINDS: [&str; 19] = [
    "model_spec",
    "planted_truth",
    "foundry_report",
    "fuzz_report",
    "identifiability",
    "axis_twins",
    "math_validation",
    "declare_validation",
    "emergent_validation",
    "cast_report",
    "killrate",
    "killrate_request",
    "killrate_summary",
    "killrate_summary_request",
    "rule_killrate_request",
    "judge_calibration",
    "judge_calibration_request",
    "substitution_certificate",
    "substitution_request",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 19] = [
    ("model_spec", SCHEMA_MODEL_SPEC),
    ("planted_truth", SCHEMA_PLANTED_TRUTH),
    ("foundry_report", SCHEMA_FOUNDRY_REPORT),
    ("fuzz_report", SCHEMA_FUZZ_REPORT),
    ("identifiability", SCHEMA_IDENTIFIABILITY),
    ("axis_twins", SCHEMA_FOUNDRY_AXIS_TWINS),
    ("math_validation", SCHEMA_MATH_VALIDATION),
    ("declare_validation", SCHEMA_DECLARE_VALIDATION),
    ("emergent_validation", SCHEMA_EMERGENT_VALIDATION),
    ("cast_report", SCHEMA_CAST_REPORT),
    ("killrate", SCHEMA_KILLRATE),
    ("killrate_request", SCHEMA_KILLRATE_REQUEST),
    ("killrate_summary", SCHEMA_KILLRATE_SUMMARY),
    ("killrate_summary_request", SCHEMA_KILLRATE_SUMMARY_REQUEST),
    ("rule_killrate_request", SCHEMA_RULE_KILLRATE_REQUEST),
    ("judge_calibration", SCHEMA_JUDGE_CALIBRATION),
    ("judge_calibration_request", SCHEMA_JUDGE_CALIBRATION_REQUEST),
    ("substitution_certificate", SCHEMA_SUBSTITUTION_CERTIFICATE),
    ("substitution_request", SCHEMA_SUBSTITUTION_REQUEST),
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
        "model_spec" => schema_for!(ModelSpec),
        "planted_truth" => schema_for!(PlantedTruth),
        "foundry_report" => schema_for!(FoundryReport),
        "fuzz_report" => schema_for!(FuzzReport),
        "identifiability" => schema_for!(Identifiability),
        "axis_twins" => schema_for!(AxisTwins),
        "math_validation" => schema_for!(ValidationReport),
        "declare_validation" => schema_for!(ValidationReport),
        "emergent_validation" => schema_for!(EmergentValidationReport),
        "cast_report" => schema_for!(CastReport),
        "killrate" => schema_for!(KillrateReport),
        "killrate_request" => schema_for!(KillrateRequest),
        "killrate_summary" => schema_for!(KillrateSummary),
        "killrate_summary_request" => schema_for!(KillrateSummaryRequest),
        "rule_killrate_request" => schema_for!(RuleKillrateRequest),
        "judge_calibration" => schema_for!(JudgeCalibration),
        "judge_calibration_request" => schema_for!(CalibrationRequest),
        "substitution_certificate" => schema_for!(SubstitutionCertificate),
        "substitution_request" => schema_for!(SubstitutionRequest),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("foundry schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;

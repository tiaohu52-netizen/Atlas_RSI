//! 登记模型构造、替代性检查和判定规则评估的操作。
//!
//! `calibrate_judge` 从提供的标签和判定结果计算误收与漏收。
//! `substitute` 检查真值、配对构造、留出测量和范围。
//! `measure_killrate` 按请求修改报告，并检查规则是否识别这些改动。

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_foundry::{
    calibrate_judge, certify_substitution, measure_killrate, summarize_killrate, CalibrationError,
    CalibrationRequest, KillrateRequest, KillrateSummaryRequest, SubstitutionError,
    SubstitutionRequest, SCHEMA_JUDGE_CALIBRATION, SCHEMA_JUDGE_CALIBRATION_REQUEST,
    SCHEMA_KILLRATE, SCHEMA_KILLRATE_REQUEST, SCHEMA_KILLRATE_SUMMARY,
    SCHEMA_KILLRATE_SUMMARY_REQUEST, SCHEMA_SUBSTITUTION_CERTIFICATE, SCHEMA_SUBSTITUTION_REQUEST,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 铸造厂组件（P4 接入；纯算术，只聚合已收集的裁判判定）。
pub struct FoundryComponents;

impl ComponentAdapter for FoundryComponents {
    fn component(&self) -> Component {
        Component {
            id: "foundry".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "foundry",
                    "calibrate_judge",
                    &[(
                        "request",
                        SCHEMA_JUDGE_CALIBRATION_REQUEST,
                        "code_version + z + sealed_set_digest + cases (should_reject / should_accept verdicts)",
                    )],
                    (
                        "judge_calibration",
                        SCHEMA_JUDGE_CALIBRATION,
                        "false_accept / false_reject rates with Wilson CI, recomputed from cases",
                    ),
                    true,
                    None,
                ),
                operation(
                    "foundry",
                    "substitute",
                    &[(
                        "request",
                        SCHEMA_SUBSTITUTION_REQUEST,
                        "spec_digest + anchor_digest + per-quantity rows (four criteria + in_domain)",
                    )],
                    (
                        "substitution_certificate",
                        SCHEMA_SUBSTITUTION_CERTIFICATE,
                        "per-quantity verdict (recovered / refuted / undetermined), recomputed from criteria; no extrapolation",
                    ),
                    true,
                    None,
                ),
                operation(
                    "foundry",
                    "measure_killrate",
                    &[(
                        "request",
                        SCHEMA_KILLRATE_REQUEST,
                        "report (math / declare / emergent / cast) + report_id + caller-declared mutations (pointer + replacement)",
                    )],
                    (
                        "killrate",
                        SCHEMA_KILLRATE,
                        "per-mutation killed / vacuous / skipped, recomputed by re-running the family kernel on each mutant",
                    ),
                    true,
                    None,
                ),
                operation(
                    "foundry",
                    "summarize_killrate",
                    &[(
                        "request",
                        SCHEMA_KILLRATE_SUMMARY_REQUEST,
                        "reports (existing foundry_killrate ledgers) + declared_families (caller-declared scope) + provenance",
                    )],
                    (
                        "killrate_summary",
                        SCHEMA_KILLRATE_SUMMARY,
                        "per-family killed / vacuous / skipped with vacuous pointers, uncovered families named, all_vacuous_zero only when every declared family has a ledger and zero vacuous",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading model payloads".into(),
                "running the judge itself (consumes already-collected verdicts)".into(),
                "modifying check rules".into(),
                "expanding the sealed set on the user's behalf".into(),
                "filling missing calibration samples with zero".into(),
                "executing forward passes for anchor measurements (consumes session artifacts)".into(),
                "extrapolating substitutability outside the declared domain".into(),
                "hardcoding killrate mutations (the caller declares each injection)".into(),
                "running the judge on live models for killrate (re-runs the kernel on an already-produced report)".into(),
                "hardcoding the family list for killrate summaries (the caller declares declared_families)".into(),
                "treating a declared family without a ledger as covered (missing reports are named, never green)".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// Invoke one foundry operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "foundry.calibrate_judge" => {
            let request = match parse::<CalibrationRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match calibrate_judge(&request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(CalibrationError::Invalid(reason)) => failure(
                    operation,
                    ResultStatus::Error,
                    "foundry_calibration_invalid",
                    "request",
                    reason,
                    "supply a finite positive z, a code_version, and a non-empty sealed set of judge verdicts",
                ),
            }
        }
        "foundry.substitute" => {
            let request = match parse::<SubstitutionRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match certify_substitution(&request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(SubstitutionError::Invalid(reason)) => failure(
                    operation,
                    ResultStatus::Error,
                    "foundry_substitution_invalid",
                    "request",
                    reason,
                    "supply spec_digest, anchor_digest, and non-empty per-quantity rows with provenance",
                ),
            }
        }
        "foundry.measure_killrate" => {
            let request = match parse::<KillrateRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match measure_killrate(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(reason) => failure(
                    operation,
                    ResultStatus::Error,
                    "foundry_killrate_invalid",
                    "request",
                    reason,
                    "supply a foundry-family report, a report_id, and a non-empty set of caller-declared mutations",
                ),
            }
        }
        "foundry.summarize_killrate" => {
            let request = match parse::<KillrateSummaryRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match summarize_killrate(request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(reason) => failure(
                    operation,
                    ResultStatus::Error,
                    "foundry_killrate_summary_invalid",
                    "request",
                    reason,
                    "supply self-consistent foundry_killrate ledgers, a non-empty duplicate-free declared_families list, and provenance",
                ),
            }
        }
        other => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown foundry operation {other}"),
            "use a declared foundry operation",
        ),
    }
}
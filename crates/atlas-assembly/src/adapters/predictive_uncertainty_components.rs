//! 模型自身预测分布的不确定度 / 校准（X3 裁决接入）。
//!
//! X3 的裁决是 `组件`：对象是「模型对任务 T 的自身预测分布」的语义熵、认知-偶然分解、
//! 置信度校准与 split-conformal 覆盖。本 adapter 把两份 kind 接成四个可调用端口，并把
//! 三态语义（`missing` / `undetermined` / `needs_backend`）如实映射到组件协议状态。
//!
//! 边界：本组件**不生成采样、不做蕴含聚类、不产 ensemble / 参数后验**、不加载模型、
//! 不执行前向。采样概率 + 聚类 id、ensemble + 权重、confidence + 标签、校准集分数全部
//! 由调用方注入。缺这些 backend ⇒ `needs_backend`。token 级熵复用既有 `atlas.entropy`
//! 公式作 building block，不重造；测量误差传播（`uncertainty.*`）与训练增益校准
//! （`prescribe.calibrate`）对象不同，不混。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_predictive_uncertainty::{
    evaluate_calibration, evaluate_conformal, evaluate_decompose, evaluate_semantic_entropy,
    PredictiveUncertaintyError, PredictiveUncertaintyRequest, SCHEMA_PREDICTIVE_UNCERTAINTY,
    SCHEMA_PREDICTIVE_UNCERTAINTY_REQUEST,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 预测不确定度组件（X3 接入；纯算术，不生成采样、不聚类蕴含、不产 ensemble 后验）。
pub struct PredictiveUncertaintyComponents;

impl ComponentAdapter for PredictiveUncertaintyComponents {
    fn component(&self) -> Component {
        Component {
            id: "predictive_uncertainty".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "predictive_uncertainty",
                    "semantic_entropy",
                    &[(
                        "request",
                        SCHEMA_PREDICTIVE_UNCERTAINTY_REQUEST,
                        "samples: [{prob, cluster_id}]；采样概率 + 蕴含聚类 id 由调用方注入，本组件不生成采样、不聚类",
                    )],
                    (
                        "reading",
                        SCHEMA_PREDICTIVE_UNCERTAINTY,
                        "semantic entropy (nats) + closed-form reference + honest status",
                    ),
                    true,
                    None,
                ),
                operation(
                    "predictive_uncertainty",
                    "decompose",
                    &[(
                        "request",
                        SCHEMA_PREDICTIVE_UNCERTAINTY_REQUEST,
                        "ensemble: [{probs, weight}]；ensemble / 参数后验由调用方注入，本组件不产后验",
                    )],
                    (
                        "reading",
                        SCHEMA_PREDICTIVE_UNCERTAINTY,
                        "epistemic MI + total/aleatoric decomposition + pbar",
                    ),
                    true,
                    None,
                ),
                operation(
                    "predictive_uncertainty",
                    "calibration",
                    &[(
                        "request",
                        SCHEMA_PREDICTIVE_UNCERTAINTY_REQUEST,
                        "conf + correct (labels) + bins；标签是 reference，缺标签不造参照",
                    )],
                    (
                        "reading",
                        SCHEMA_PREDICTIVE_UNCERTAINTY,
                        "ECE + reliability diagram (empty bins skipped)",
                    ),
                    true,
                    None,
                ),
                operation(
                    "predictive_uncertainty",
                    "conformal",
                    &[(
                        "request",
                        SCHEMA_PREDICTIVE_UNCERTAINTY_REQUEST,
                        "scores + alpha + optional query_probs；校准集分数由调用方注入",
                    )],
                    (
                        "reading",
                        SCHEMA_PREDICTIVE_UNCERTAINTY,
                        "conformal threshold + expected coverage k/(n+1) + prediction set",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "generating model samples or decoding".into(),
                "entailment clustering of samples".into(),
                "producing an ensemble or parameter posterior".into(),
                "loading model weights or running a forward pass".into(),
                "training or fine-tuning".into(),
                "mutating model weights".into(),
                "deciding for the user".into(),
                "fabricating a reference when labels are absent".into(),
                "upgrading synthetic-only to real_evidence".into(),
                "re-owning token-level entropy (atlas.entropy is reused as a building block)".into(),
                "mixing measurement-error propagation or training-gain calibration into this object".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把三态语义映射到组件协议状态。
fn status_of(error: &PredictiveUncertaintyError) -> ResultStatus {
    match error {
        PredictiveUncertaintyError::Missing(_) => ResultStatus::NeedsInput,
        PredictiveUncertaintyError::Undetermined(_) => ResultStatus::Undetermined,
        PredictiveUncertaintyError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &PredictiveUncertaintyError) -> &'static str {
    match error {
        PredictiveUncertaintyError::Missing(_) => "predictive_uncertainty_input_missing",
        PredictiveUncertaintyError::Undetermined(_) => "predictive_uncertainty_undetermined",
        PredictiveUncertaintyError::NeedsBackend(_) => "predictive_uncertainty_backend_required",
    }
}

/// 把 [`PredictiveUncertaintyError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: PredictiveUncertaintyError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared samples/ensemble/labels/scores field or complete the named backend",
    )
}

/// 解析请求（四个 operation 共用一份请求端口）。
fn parse_request(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<PredictiveUncertaintyRequest, OperationResult> {
    parse::<PredictiveUncertaintyRequest>(operation, inputs, "request")
}

/// Invoke one predictive_uncertainty operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "predictive_uncertainty.semantic_entropy" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_semantic_entropy(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "predictive_uncertainty.decompose" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_decompose(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "predictive_uncertainty.calibration" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_calibration(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "predictive_uncertainty.conformal" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_conformal(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown predictive_uncertainty operation {}", operation.id),
            "use a declared predictive_uncertainty operation",
        ),
    }
}

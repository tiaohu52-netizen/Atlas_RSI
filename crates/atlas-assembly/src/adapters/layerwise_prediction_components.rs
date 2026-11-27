//! 中间层预测解码（X8 裁决接入）。
//!
//! X8 的裁决是 `组件`：对象是「冻结模型在声明内部站点上的自身预测分布」——logit lens、
//! affine tuned lens、逐层收敛。本 adapter 把两份 kind 接成三个可调用端口，并把三态
//! 语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何隐藏状态 / unembedding / logits payload，不加载任何模型，不执行
//! 前向，不训练或修改模型权重。隐藏状态、声明 unembedding、最终 logits、校准/评估划分
//! 与阈值都是调用方注入的声明输入；缺这些 backend ⇒ `needs_backend`。
//! 与 X3 `predictive.*`（最终输出不确定度）、J8 `representation.compare`（CKA/Procrustes
//! 几何）、X1 `causal.*`（干预 effect）不混：lens 高一致不是因果使用，低秩丢掉的方向
//! 不能由只读 `h_l` 的仿射 lens 恢复。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_layerwise_prediction::{
    evaluate_convergence, evaluate_logit_lens, evaluate_tuned_lens, LayerwisePredictionError,
    LayerwisePredictionRequest, SCHEMA_LAYERWISE_PREDICTION, SCHEMA_LAYERWISE_PREDICTION_REQUEST,
    NON_AUTHORITIES,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 中间层预测解码组件（X8 接入；纯算术，不加载模型）。
pub struct LayerwisePredictionComponents;

impl ComponentAdapter for LayerwisePredictionComponents {
    fn component(&self) -> Component {
        Component {
            id: "layerwise_prediction".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "layerwise_prediction",
                    "logit_lens",
                    &[(
                        "request",
                        SCHEMA_LAYERWISE_PREDICTION_REQUEST,
                        "declared sites (hidden states + norm convention) + declared unembedding (matrix/bias) + optional final logits; no payload read",
                    )],
                    (
                        "reading",
                        SCHEMA_LAYERWISE_PREDICTION,
                        "per-layer logit-lens KL/top1 against the final distribution; the lens is an estimator, not a causal claim",
                    ),
                    true,
                    None,
                ),
                operation(
                    "layerwise_prediction",
                    "tuned_lens",
                    &[(
                        "request",
                        SCHEMA_LAYERWISE_PREDICTION_REQUEST,
                        "declared calibration/evaluation split + ridge + hidden states and final logits; no payload read",
                    )],
                    (
                        "reading",
                        SCHEMA_LAYERWISE_PREDICTION,
                        "fitted affine lens + held-out KL/top1; calibration and evaluation splits are isolated",
                    ),
                    true,
                    None,
                ),
                operation(
                    "layerwise_prediction",
                    "convergence",
                    &[(
                        "request",
                        SCHEMA_LAYERWISE_PREDICTION_REQUEST,
                        "per-layer metrics + declared tau_kl/tau_top1; no payload read",
                    )],
                    (
                        "reading",
                        SCHEMA_LAYERWISE_PREDICTION,
                        "earliest layer meeting both thresholds, or undetermined when no layer qualifies",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: NON_AUTHORITIES.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 X8 的三态语义映射到组件协议状态。
fn status_of(error: &LayerwisePredictionError) -> ResultStatus {
    match error {
        LayerwisePredictionError::Missing(_) => ResultStatus::NeedsInput,
        LayerwisePredictionError::Undetermined(_) => ResultStatus::Undetermined,
        LayerwisePredictionError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &LayerwisePredictionError) -> &'static str {
    match error {
        LayerwisePredictionError::Missing(_) => "layerwise_prediction_input_missing",
        LayerwisePredictionError::Undetermined(_) => "layerwise_prediction_undetermined",
        LayerwisePredictionError::NeedsBackend(_) => "layerwise_prediction_backend_required",
    }
}

/// 把 [`LayerwisePredictionError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: LayerwisePredictionError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared hidden states/unembedding/calibration split/thresholds or complete the named backend",
    )
}

/// Invoke one layerwise_prediction operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "layerwise_prediction.logit_lens" => {
            let request = match parse::<LayerwisePredictionRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_logit_lens(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "layerwise_prediction.tuned_lens" => {
            let request = match parse::<LayerwisePredictionRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_tuned_lens(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "layerwise_prediction.convergence" => {
            let request = match parse::<LayerwisePredictionRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_convergence(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown layerwise_prediction operation {}", operation.id),
            "use a declared layerwise_prediction operation",
        ),
    }
}

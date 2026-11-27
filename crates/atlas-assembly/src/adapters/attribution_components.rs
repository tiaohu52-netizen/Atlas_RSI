//! 知识定位与影响函数（X5 裁决接入）。
//!
//! X5 的裁决是 `组件`：对象是「训练样本重加权的局部影响 `I_up`」与「归因→因果消融的
//! 知识定位核验」。本 adapter 把两份 kind 接成四个只读 operation，并把三态语义如实映射
//! 到组件协议状态。
//!
//! 边界：本组件不训练、不微调、不加载权重、不计算精确 LOO、不把一阶影响近似当精确删除
//! 效应、不把归因分数当因果效应、不在冗余通道下宣称唯一知识位置。缺 L2 激活 / L4 梯度 /
//! L2 消融后端 ⇒ `needs_backend`（缺受控后端）。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_attribution::{
    evaluate_influence, evaluate_integrated_gradients, evaluate_localize,
    evaluate_self_influence, AttributionError, AttributionRequest,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 归因组件（X5 接入；纯算术，不训练、不加载模型）。
pub struct AttributionComponents;

impl ComponentAdapter for AttributionComponents {
    fn component(&self) -> Component {
        Component {
            id: "attribution".into(),
            version: "1".into(),
            operations: vec![
                // X5 接入（裁决 `组件`）：Estimand A 训练样本重加权局部影响（L4 梯度面）。
                operation(
                    "attribution",
                    "influence",
                    &[(
                        "request",
                        atlas_attribution::SCHEMA_ATTRIBUTION_REQUEST,
                        "g_train / g_test / hessian / damping; no model loaded, no exact LOO refit",
                    )],
                    (
                        "reading",
                        atlas_attribution::SCHEMA_ATTRIBUTION,
                        "I_up = -g_test^T (H+damping I)^-1 g_train; first-order local approximation, not exact deletion",
                    ),
                    true,
                    None,
                ),
                // X5 接入：自影响（同一 estimand，g_test = g_train）。
                operation(
                    "attribution",
                    "self_influence",
                    &[(
                        "request",
                        atlas_attribution::SCHEMA_ATTRIBUTION_REQUEST,
                        "g / hessian / damping; no model loaded, no exact LOO refit",
                    )],
                    (
                        "reading",
                        atlas_attribution::SCHEMA_ATTRIBUTION,
                        "I_up(z,z) = -g^T (H+damping I)^-1 g; sign guaranteed only for positive-definite H",
                    ),
                    true,
                    None,
                ),
                // X5 接入：Estimand B 归因分数（沿显式 baseline 的积分梯度）。
                operation(
                    "attribution",
                    "integrated_gradients",
                    &[(
                        "request",
                        atlas_attribution::SCHEMA_ATTRIBUTION_REQUEST,
                        "h / baseline / steps / margin_weights; baseline and steps are explicit inputs",
                    )],
                    (
                        "reading",
                        atlas_attribution::SCHEMA_ATTRIBUTION,
                        "right-Riemann IG vector; completeness sum(IG) = m(h) - m(baseline)",
                    ),
                    true,
                    None,
                ),
                // X5 接入：Estimand B 定位裁决（归因 top-k 对单/联合消融证据）。
                operation(
                    "attribution",
                    "localize",
                    &[(
                        "request",
                        atlas_attribution::SCHEMA_ATTRIBUTION_REQUEST,
                        "top_attr_units / single_effects / joint_effect / m0 / necessity_frac + backend flags",
                    )],
                    (
                        "reading",
                        atlas_attribution::SCHEMA_ATTRIBUTION,
                        "supported / redundant_or_distributed / undetermined; no unique location under redundancy",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: atlas_attribution::NON_AUTHORITIES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 X5 的三态语义映射到组件协议状态。
fn attribution_status_of(error: &AttributionError) -> ResultStatus {
    match error {
        AttributionError::Missing(_) => ResultStatus::NeedsInput,
        AttributionError::Undetermined(_) => ResultStatus::Undetermined,
        AttributionError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn attribution_code_of(error: &AttributionError) -> &'static str {
    match error {
        AttributionError::Missing(_) => "attribution_input_missing",
        AttributionError::Undetermined(_) => "attribution_undetermined",
        AttributionError::NeedsBackend(_) => "attribution_backend_required",
    }
}

/// 把 [`AttributionError`] 变成带原因与解锁条件的失败结果。
fn attribution_failure_of(operation: &Operation, error: AttributionError) -> OperationResult {
    failure(
        operation,
        attribution_status_of(&error),
        attribution_code_of(&error),
        "request",
        error.reason(),
        "supply the declared gradients/curvature/activation/ablation evidence or complete the named L2/L4 backend",
    )
}

/// 解析归因请求（四个 operation 共用）。
fn parse_request(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<AttributionRequest, OperationResult> {
    parse::<AttributionRequest>(operation, inputs, "request")
}

/// Invoke one attribution operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "attribution.influence" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_influence(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => attribution_failure_of(operation, error),
            }
        }
        "attribution.self_influence" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_self_influence(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => attribution_failure_of(operation, error),
            }
        }
        "attribution.integrated_gradients" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_integrated_gradients(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => attribution_failure_of(operation, error),
            }
        }
        "attribution.localize" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_localize(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => attribution_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown attribution operation {}", operation.id),
            "use a declared attribution operation",
        ),
    }
}

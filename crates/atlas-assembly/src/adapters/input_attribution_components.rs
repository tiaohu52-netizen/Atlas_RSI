//! 输入 / token 归因（X10 裁决接入）。
//!
//! X10 的裁决是 `组件`：对象是「一次冻结模型推理的输入在声明 baseline 与声明读出下，各位置
//! 对读出的归因」。本 adapter 把两份 kind 接成四个只读 operation，并把三态语义如实映射到
//! 组件协议状态。
//!
//! 边界：本组件不训练、不加载权重、不执行前向/反向、不把归因分数当因果机制、不隐藏 baseline
//! 依赖、不把 occlusion 等同 do-intervention、不在声明预算外声称 exact Shapley。缺 L4 梯度 /
//! L3 黑盒读出 / 真实 tokenizer ⇒ `needs_backend`（缺受控后端）。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_input_attribution::{
    evaluate_integrated_gradients, evaluate_occlusion, evaluate_saliency, evaluate_shapley,
    InputAttributionError, InputAttributionRequest,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 输入归因组件（X10 接入；纯算术，不训练、不加载模型）。
pub struct InputAttributionComponents;

impl ComponentAdapter for InputAttributionComponents {
    fn component(&self) -> Component {
        Component {
            id: "input_attribution".into(),
            version: "1".into(),
            operations: vec![
                // X10 接入：saliency（每位置梯度 L2 范数；baseline 不参与）。
                operation(
                    "input_attribution",
                    "saliency",
                    &[(
                        "request",
                        atlas_input_attribution::SCHEMA_INPUT_ATTRIBUTION_REQUEST,
                        "declared per-position gradient witness + tokenization/readout/unit; no payload read, baseline does not participate",
                    )],
                    (
                        "reading",
                        atlas_input_attribution::SCHEMA_INPUT_ATTRIBUTION,
                        "s_i = ||d y / d x_i||_2; local sensitivity, not complete or causal",
                    ),
                    true,
                    None,
                ),
                // X10 接入：integrated gradients（显式 baseline 的直线路径积分）。
                operation(
                    "input_attribution",
                    "integrated_gradients",
                    &[(
                        "request",
                        atlas_input_attribution::SCHEMA_INPUT_ATTRIBUTION_REQUEST,
                        "input + explicit per-position baseline + steps + declared gradient witness (linear margin weights); baseline is explicit, never a population mean",
                    )],
                    (
                        "reading",
                        atlas_input_attribution::SCHEMA_INPUT_ATTRIBUTION,
                        "IG_i = (x_i-b_i) * mean_s grad_i; completeness sum(IG) = v(x)-v(baseline) for the declared linear readout",
                    ),
                    true,
                    None,
                ),
                // X10 接入：occlusion（单点替换，黑盒读出；不是结构 do）。
                operation(
                    "input_attribution",
                    "occlusion",
                    &[(
                        "request",
                        atlas_input_attribution::SCHEMA_INPUT_ATTRIBUTION_REQUEST,
                        "input + explicit baseline + declared evaluable readout witness; off-manifold single-position replacement",
                    )],
                    (
                        "reading",
                        atlas_input_attribution::SCHEMA_INPUT_ATTRIBUTION,
                        "occ_i = v(x) - v(x with x_i <- b_i); not a structural do-intervention",
                    ),
                    true,
                    None,
                ),
                // X10 接入：exact Shapley（枚举 2^n coalition；超预算 ⇒ undetermined）。
                operation(
                    "input_attribution",
                    "shapley",
                    &[(
                        "request",
                        atlas_input_attribution::SCHEMA_INPUT_ATTRIBUTION_REQUEST,
                        "declared value function witness + coalition budget + mode/seed; exact only within the declared budget",
                    )],
                    (
                        "reading",
                        atlas_input_attribution::SCHEMA_INPUT_ATTRIBUTION,
                        "exact Shapley phi_i with empty-coalition reference; monte_carlo is undetermined, never silently exact",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: atlas_input_attribution::NON_AUTHORITIES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 X10 的三态语义映射到组件协议状态。
fn input_attribution_status_of(error: &InputAttributionError) -> ResultStatus {
    match error {
        InputAttributionError::Missing(_) => ResultStatus::NeedsInput,
        InputAttributionError::Undetermined(_) => ResultStatus::Undetermined,
        InputAttributionError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn input_attribution_code_of(error: &InputAttributionError) -> &'static str {
    match error {
        InputAttributionError::Missing(_) => "input_attribution_input_missing",
        InputAttributionError::Undetermined(_) => "input_attribution_undetermined",
        InputAttributionError::NeedsBackend(_) => "input_attribution_backend_required",
    }
}

/// 把 [`InputAttributionError`] 变成带原因与解锁条件的失败结果。
fn input_attribution_failure_of(
    operation: &Operation,
    error: InputAttributionError,
) -> OperationResult {
    failure(
        operation,
        input_attribution_status_of(&error),
        input_attribution_code_of(&error),
        "request",
        error.reason(),
        "supply the declared gradients/baseline/readout/value-function witness or complete the named L3/L4 backend",
    )
}

/// 解析输入归因请求（四个 operation 共用）。
fn parse_request(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<InputAttributionRequest, OperationResult> {
    parse::<InputAttributionRequest>(operation, inputs, "request")
}

/// Invoke one input attribution operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "input_attribution.saliency" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_saliency(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => input_attribution_failure_of(operation, error),
            }
        }
        "input_attribution.integrated_gradients" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_integrated_gradients(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => input_attribution_failure_of(operation, error),
            }
        }
        "input_attribution.occlusion" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_occlusion(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => input_attribution_failure_of(operation, error),
            }
        }
        "input_attribution.shapley" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_shapley(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => input_attribution_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown input_attribution operation {}", operation.id),
            "use a declared input_attribution operation",
        ),
    }
}

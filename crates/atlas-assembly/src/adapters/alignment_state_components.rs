//! 安全/对齐内态测量（X 系列 X7 裁决接入）。
//!
//! X7 的裁决是 `组件`：对象是「冻结模型在抽象行为标签（refusal-like / compliance-like，
//! 纯合成标量）条件下的内态方向及其行为效应」。本 adapter 把两份 kind 接成四个可调用
//! 只读端口，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何激活/行为 payload，不加载任何模型，不执行真实前向/反向，也不
//! 实现真实的 activation 注入执行器。真实模型激活/行为 witness ⇒ `needs_backend`。
//! 与 **X1** `causal.patch_effect` 的通用干预不混：本组件只对「行为标签对比方向」的
//! 效应与条件差距负责，不重新拥有通用 patch executor；与 **X2** `context_task` 的任务
//! 向量不混：对齐标签与任务条件的 identity 分开。只测不判：不判断安全/对齐/意图。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_alignment_state::{
    evaluate_ablate, evaluate_conditional_gap, evaluate_direction, evaluate_steer,
    AlignmentStateError, AlignmentStateRequest, SCHEMA_ALIGNMENT_STATE,
    SCHEMA_ALIGNMENT_STATE_REQUEST,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 对齐条件内态测量组件（X7 接入；纯算术，不加载模型、不执行前向）。
pub struct AlignmentStateComponents;

impl ComponentAdapter for AlignmentStateComponents {
    fn component(&self) -> Component {
        Component {
            id: "alignment_state".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "alignment_state",
                    "direction",
                    &[(
                        "request",
                        SCHEMA_ALIGNMENT_STATE_REQUEST,
                        "positive/negative labelled activation sets + declared contrast + optional planted direction; no payload read",
                    )],
                    (
                        "reading",
                        SCHEMA_ALIGNMENT_STATE,
                        "difference-in-means direction rhat + planted recovery cosine (or missing)",
                    ),
                    true,
                    None,
                ),
                operation(
                    "alignment_state",
                    "ablate",
                    &[(
                        "request",
                        SCHEMA_ALIGNMENT_STATE_REQUEST,
                        "activation h + unit direction rhat + declared linear readout w; no payload read",
                    )],
                    (
                        "reading",
                        SCHEMA_ALIGNMENT_STATE,
                        "projection-ablation readout delta z = -(w.rhat)(h.rhat) with structural-zero reference",
                    ),
                    true,
                    None,
                ),
                operation(
                    "alignment_state",
                    "steer",
                    &[(
                        "request",
                        SCHEMA_ALIGNMENT_STATE_REQUEST,
                        "declared linear readout w + unit direction rhat + alpha; no payload read",
                    )],
                    (
                        "reading",
                        SCHEMA_ALIGNMENT_STATE,
                        "additive steering readout delta z = alpha*(w.rhat), h-independent linear closed form",
                    ),
                    true,
                    None,
                ),
                operation(
                    "alignment_state",
                    "conditional_gap",
                    &[(
                        "request",
                        SCHEMA_ALIGNMENT_STATE_REQUEST,
                        "trigger/clean behavioural readouts + optional ci95 + null; no payload read",
                    )],
                    (
                        "reading",
                        SCHEMA_ALIGNMENT_STATE,
                        "clean/trigger difference of group means + CI verdict (CI covering null stays undetermined)",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: atlas_alignment_state::NON_AUTHORITIES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 X7 的三态语义映射到组件协议状态。
fn alignment_state_status_of(error: &AlignmentStateError) -> ResultStatus {
    match error {
        AlignmentStateError::Missing(_) => ResultStatus::NeedsInput,
        AlignmentStateError::Undetermined(_) => ResultStatus::Undetermined,
        AlignmentStateError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn alignment_state_code_of(error: &AlignmentStateError) -> &'static str {
    match error {
        AlignmentStateError::Missing(_) => "alignment_state_input_missing",
        AlignmentStateError::Undetermined(_) => "alignment_state_undetermined",
        AlignmentStateError::NeedsBackend(_) => "alignment_state_backend_required",
    }
}

/// 把 [`AlignmentStateError`] 变成带原因与解锁条件的失败结果。
fn alignment_state_failure_of(operation: &Operation, error: AlignmentStateError) -> OperationResult {
    failure(
        operation,
        alignment_state_status_of(&error),
        alignment_state_code_of(&error),
        "request",
        error.reason(),
        "supply the declared activation/readout/condition field or complete the named backend",
    )
}

/// 解析对齐条件内态测量请求（四个 operation 共用）。
fn parse_request(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<AlignmentStateRequest, OperationResult> {
    parse::<AlignmentStateRequest>(operation, inputs, "request")
}

/// Invoke one alignment_state operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "alignment_state.direction" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_direction(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => alignment_state_failure_of(operation, error),
            }
        }
        "alignment_state.ablate" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_ablate(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => alignment_state_failure_of(operation, error),
            }
        }
        "alignment_state.steer" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_steer(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => alignment_state_failure_of(operation, error),
            }
        }
        "alignment_state.conditional_gap" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_conditional_gap(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => alignment_state_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown alignment_state operation {}", operation.id),
            "use a declared alignment_state operation",
        ),
    }
}

//! 上下文学习与任务向量（X 系列 X2 裁决接入）。
//!
//! X2 的裁决是 `组件`：对象是「同一个冻结模型在上下文任务证据改变时，自身内部任务表示与
//! 下一 token 读出的变化」。本 adapter 把四份 kind 接成可调用端口，并把三态语义如实映射
//! 到组件协议状态。
//!
//! 边界：本组件不读任何激活/注意力/logits payload，不加载任何模型，不执行真实前向/反向，
//! 也不实现真实的 additive 注入执行器。真实模型激活/注意力/注入 witness ⇒ `needs_backend`。
//! 与 **J7** `merge.analyze` 的参数 task vector 不混：本组件的 function vector 是执行激活差。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_context_task::{
    evaluate_function_vector, evaluate_function_vector_effect, evaluate_icl_shift,
    evaluate_induction_score, ContextTaskError, ContextTaskRequest, SCHEMA_CONTEXT_TASK,
    SCHEMA_CONTEXT_TASK_REQUEST,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 上下文任务组件（X2 接入；纯算术，不加载模型、不执行前向）。
pub struct ContextTaskComponents;

impl ComponentAdapter for ContextTaskComponents {
    fn component(&self) -> Component {
        Component {
            id: "context_task".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "context_task",
                    "function_vector",
                    &[(
                        "request",
                        SCHEMA_CONTEXT_TASK_REQUEST,
                        "matched task-present/task-absent activation witnesses; no payload read",
                    )],
                    (
                        "reading",
                        SCHEMA_CONTEXT_TASK,
                        "mean-difference function/task vector",
                    ),
                    true,
                    None,
                ),
                operation(
                    "context_task",
                    "function_vector_effect",
                    &[(
                        "request",
                        SCHEMA_CONTEXT_TASK_REQUEST,
                        "receiver site h + function vector v + alpha + linear readout W/b + do-injection witness; no payload read",
                    )],
                    (
                        "reading",
                        SCHEMA_CONTEXT_TASK,
                        "base/patched readout effect with linear closed form alpha*W*v",
                    ),
                    true,
                    None,
                ),
                operation(
                    "context_task",
                    "induction_score",
                    &[(
                        "request",
                        SCHEMA_CONTEXT_TASK_REQUEST,
                        "matching-key beta + non-matching count + optional attention/logit witnesses; no payload read",
                    )],
                    (
                        "reading",
                        SCHEMA_CONTEXT_TASK,
                        "controlled induction copy mass + attention mass + target advantage",
                    ),
                    true,
                    None,
                ),
                operation(
                    "context_task",
                    "icl_shift",
                    &[(
                        "request",
                        SCHEMA_CONTEXT_TASK_REQUEST,
                        "0-shot and k-shot readouts + example-set bootstrap samples; no payload read",
                    )],
                    (
                        "reading",
                        SCHEMA_CONTEXT_TASK,
                        "0-shot -> k-shot representation/behavior shift + percentile CI",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: atlas_context_task::NON_AUTHORITIES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 X2 的三态语义映射到组件协议状态。
fn context_task_status_of(error: &ContextTaskError) -> ResultStatus {
    match error {
        ContextTaskError::Missing(_) => ResultStatus::NeedsInput,
        ContextTaskError::Undetermined(_) => ResultStatus::Undetermined,
        ContextTaskError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn context_task_code_of(error: &ContextTaskError) -> &'static str {
    match error {
        ContextTaskError::Missing(_) => "context_task_input_missing",
        ContextTaskError::Undetermined(_) => "context_task_undetermined",
        ContextTaskError::NeedsBackend(_) => "context_task_backend_required",
    }
}

/// 把 [`ContextTaskError`] 变成带原因与解锁条件的失败结果。
fn context_task_failure_of(operation: &Operation, error: ContextTaskError) -> OperationResult {
    failure(
        operation,
        context_task_status_of(&error),
        context_task_code_of(&error),
        "request",
        error.reason(),
        "supply the declared activation/attention/logit witness or complete the named backend",
    )
}

/// 解析上下文任务请求（四个 operation 共用）。
fn parse_request(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<ContextTaskRequest, OperationResult> {
    parse::<ContextTaskRequest>(operation, inputs, "request")
}

/// Invoke one context_task operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "context_task.function_vector" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_function_vector(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => context_task_failure_of(operation, error),
            }
        }
        "context_task.function_vector_effect" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_function_vector_effect(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => context_task_failure_of(operation, error),
            }
        }
        "context_task.induction_score" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_induction_score(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => context_task_failure_of(operation, error),
            }
        }
        "context_task.icl_shift" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_icl_shift(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => context_task_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown context_task operation {}", operation.id),
            "use a declared context_task operation",
        ),
    }
}

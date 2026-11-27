//! 随机化判定的错误预算（M 系列 M19 裁决接入）。
//!
//! M19 的裁决是 `组件`（候选名 `error_budget`）：Atlas 里所有「随机化」的结论
//! 今天都没有错误概率——`provenance` 只按摘要长度分级，却从未给出「两个不同对象
//! 被判为同一」的概率。本 adapter 把三份 operation 接成可调用端口。
//!
//! 与既有 `atlas.error_budget/1` 的划界：该 kind 已由 `atlas-uncertainty` 拥有
//! （数值误差沿推导 DAG 的组合）。本组件**不重新声明**它，而是补上随机化判定一侧
//! （通用哈希碰撞、集中不等式、Yao 极小极大），产物是姊妹 kind
//! `atlas.error_budget_randomized/1`。
//!
//! 边界：本组件不读任何模型 payload，不加载任何模型，不生成采样。真实模型摘要
//! ⇒ `needs_backend`。未声明独立时拒绝使用需要独立的定理（Hoeffding / Bernstein /
//! Bennett），可以改用 Markov / Chebyshev / Azuma。`CertKind` 的三分是类型的一部分。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_errorbudget::{
    evaluate, ErrorBudgetError, ErrorBudgetRequest, MODE_CONCENTRATION, MODE_HASH, MODE_YAO,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 随机化错误预算组件（M19 接入；纯算术，不生成采样）。
pub struct ErrorBudgetComponents;

impl ComponentAdapter for ErrorBudgetComponents {
    fn component(&self) -> Component {
        Component {
            id: "error_budget".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "error_budget",
                    "hash",
                    &[(
                        "request",
                        atlas_errorbudget::SCHEMA_ERROR_BUDGET_REQUEST,
                        "declared hash family + digest bits + key count + target error + cert kind; no payload read",
                    )],
                    (
                        "budget",
                        atlas_errorbudget::SCHEMA_ERROR_BUDGET,
                        "pairwise collision probability / probability of some collision / required bits / upgrade ceiling",
                    ),
                    true,
                    None,
                ),
                operation(
                    "error_budget",
                    "concentration",
                    &[(
                        "request",
                        atlas_errorbudget::SCHEMA_ERROR_BUDGET_REQUEST,
                        "declared inequality + n + epsilon + sampling scheme (independence / range / variance / bound); no payload read",
                    )],
                    (
                        "budget",
                        atlas_errorbudget::SCHEMA_ERROR_BUDGET,
                        "failure probability bound / theorem used / scheme gate verdict; refuses independence-requiring theorems without declared independence",
                    ),
                    true,
                    None,
                ),
                operation(
                    "error_budget",
                    "yao",
                    &[(
                        "request",
                        atlas_errorbudget::SCHEMA_ERROR_BUDGET_REQUEST,
                        "declared input distribution + per-input best deterministic cost (+ optional randomized worst case) + tolerance; no payload read",
                    )],
                    (
                        "budget",
                        atlas_errorbudget::SCHEMA_ERROR_BUDGET,
                        "Yao minimax lower bound on any randomized algorithm's worst-case expected cost",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "generating samples".into(),
                "using an independence-requiring theorem when independence was not declared".into(),
                "treating a sampled number as a proven bound".into(),
                "treating a conjectured bound as a proven bound".into(),
                "inventing a default digest length or sampling scheme".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 ErrorBudgetError 的三态语义映射到组件协议状态。
fn status_of(error: &ErrorBudgetError) -> ResultStatus {
    match error {
        ErrorBudgetError::Missing(_) => ResultStatus::NeedsInput,
        ErrorBudgetError::Undetermined(_) => ResultStatus::Undetermined,
        ErrorBudgetError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &ErrorBudgetError) -> &'static str {
    match error {
        ErrorBudgetError::Missing(_) => "error_budget_input_missing",
        ErrorBudgetError::Undetermined(_) => "error_budget_undetermined",
        ErrorBudgetError::NeedsBackend(_) => "error_budget_backend_required",
    }
}

/// 把 [`ErrorBudgetError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: ErrorBudgetError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared hash/scheme/yao field or complete the named backend",
    )
}

/// Invoke one error_budget operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    let request = match parse::<ErrorBudgetRequest>(operation, inputs, "request") {
        Ok(request) => request,
        Err(result) => return result,
    };
    let expected = match operation.id.as_str() {
        "error_budget.hash" => MODE_HASH,
        "error_budget.concentration" => MODE_CONCENTRATION,
        "error_budget.yao" => MODE_YAO,
        other => {
            return failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                "operation",
                format!("unknown error_budget operation {other}"),
                "use a declared error_budget operation",
            )
        }
    };
    if !request.mode.is_empty() && request.mode != expected {
        return failure(
            operation,
            ResultStatus::Error,
            "mode_mismatch",
            "request",
            format!(
                "operation `{expected}` 但请求 mode = `{}`",
                request.mode
            ),
            "align the request mode with the operation",
        );
    }
    match evaluate(&request) {
        Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
        Err(error) => failure_of(operation, error),
    }
}

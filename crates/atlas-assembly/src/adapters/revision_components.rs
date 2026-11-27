//! 信念修正与合流（M 系列 M13 裁决接入）。
//!
//! M13 的裁决是 `组件`：对象是「新证据进来后旧结论怎么改」——AGM 修正算子、
//! Darwiche–Pearl 递归、tier-leximax 最大一致子集与合流判定。`envelope.revalidate`
//! 与 `session.revalidate` 只做重新校验，不做修正算子；本 adapter 补这一段。
//!
//! 边界：本组件不读任何模型 payload，不加载任何模型，不假设命题逻辑之外的语法。
//! 原子是不透明的测量 token，名册由调用方声明；未声明层级永不排序；预算没有默认值，
//! 超限 ⇒ `needs_backend`。修正结果是**建议**，不是事实。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_revision::{
    evaluate_agm, evaluate_consistent, RevisionError, RevisionRequest,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 信念修正组件（M13 接入；纯命题逻辑，不发明层级）。
pub struct RevisionComponents;

impl ComponentAdapter for RevisionComponents {
    fn component(&self) -> Component {
        Component {
            id: "revision".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "revision",
                    "agm",
                    &[(
                        "request",
                        atlas_revision::SCHEMA_REVISION_REQUEST,
                        "declared atom roster + commitments (formula/tier/retractability) + evidence formula + mode + enumeration budget; no payload read",
                    )],
                    (
                        "revision",
                        atlas_revision::SCHEMA_REVISION_AGM,
                        "revised belief set / kept vs retracted commitments / AGM postulate checks / Darwiche-Pearl recursion",
                    ),
                    true,
                    None,
                ),
                operation(
                    "revision",
                    "leximax",
                    &[(
                        "request",
                        atlas_revision::SCHEMA_REVISION_REQUEST,
                        "declared atom roster + commitments with declared tiers + enumeration budget; no payload read",
                    )],
                    (
                        "consistent",
                        atlas_revision::SCHEMA_REVISION_CONSISTENT,
                        "tier-leximax maximal consistent subset / kept tier counts / belief models",
                    ),
                    true,
                    None,
                ),
                operation(
                    "revision",
                    "maxconsistent",
                    &[(
                        "request",
                        atlas_revision::SCHEMA_REVISION_REQUEST,
                        "declared atom roster + commitments + enumeration budget; no payload read",
                    )],
                    (
                        "consistent",
                        atlas_revision::SCHEMA_REVISION_CONSISTENT,
                        "maximum-cardinality consistent subset / belief models / exhaustive flag",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading knowledge-base payloads".into(),
                "assuming syntax beyond the declared propositional language".into(),
                "inventing a tier for an undeclared commitment".into(),
                "deciding what the caller should retract".into(),
                "presenting a revision result as fact rather than proposal".into(),
                "silently truncating the subset enumeration when the budget runs out".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 RevisionError 的三态语义映射到组件协议状态。
fn status_of(error: &RevisionError) -> ResultStatus {
    match error {
        RevisionError::Missing(_) => ResultStatus::NeedsInput,
        RevisionError::Undetermined(_) => ResultStatus::Undetermined,
        RevisionError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &RevisionError) -> &'static str {
    match error {
        RevisionError::Missing(_) => "revision_input_missing",
        RevisionError::Undetermined(_) => "revision_undetermined",
        RevisionError::NeedsBackend(_) => "revision_backend_required",
    }
}

/// 把 [`RevisionError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: RevisionError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared roster/commitment/evidence/budget field or complete the named backend",
    )
}

/// Invoke one revision operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    let request = match parse::<RevisionRequest>(operation, inputs, "request") {
        Ok(request) => request,
        Err(result) => return result,
    };
    match operation.id.as_str() {
        "revision.agm" => match evaluate_agm(&request) {
            Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
            Err(error) => failure_of(operation, error),
        },
        "revision.leximax" => match evaluate_consistent(&request, "tier_leximax") {
            Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
            Err(error) => failure_of(operation, error),
        },
        "revision.maxconsistent" => match evaluate_consistent(&request, "max_cardinality") {
            Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
            Err(error) => failure_of(operation, error),
        },
        other => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown revision operation {other}"),
            "use a declared revision operation",
        ),
    }
}

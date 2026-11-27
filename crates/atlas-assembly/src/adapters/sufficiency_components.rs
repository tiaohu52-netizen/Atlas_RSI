//! 信息充分性与数据处理不等式（M 系列 M4 裁决接入）。
//!
//! M4 的裁决是 `组件`：对象是「这份读数够不够回答那个问题」——数据处理不等式、
//! Blackwell 信息序、Le Cam 不足度与 Fano 界。`envelope.assess` 评的是单份证据的
//! 强度，不是两个实验之间的信息序；本 adapter 补这一段。
//!
//! 边界：本组件不读任何模型 payload，不加载任何模型，**不从样本估计分布**
//! （没有计数器、没有插件估计器、没有核密度）。没声明的分布在这里不存在。
//! Blackwell 可行性由极小 Phase-I 单纯形判定：判「是」交出核，判「否」交出可独立
//! 验证的 Farkas 向量；预算耗尽 ⇒ `needs_backend`。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_sufficiency::{
    evaluate_blackwell, evaluate_dpi, evaluate_fano, SufficiencyError, SufficiencyRequest,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 信息充分性组件（M4 接入；纯信息论，不估计分布）。
pub struct SufficiencyComponents;

impl ComponentAdapter for SufficiencyComponents {
    fn component(&self) -> Component {
        Component {
            id: "sufficiency".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "sufficiency",
                    "dpi",
                    &[(
                        "request",
                        atlas_sufficiency::SCHEMA_SUFFICIENCY_REQUEST,
                        "declared joint P(Y,X,R) + normalization tolerance + decision tolerance; no payload read",
                    )],
                    (
                        "verdict",
                        atlas_sufficiency::SCHEMA_SUFFICIENCY_DPI,
                        "data-processing verdict / I(Y;X), I(Y;R), I(Y;X|R), I(Y;R|X) / Markov witness",
                    ),
                    true,
                    None,
                ),
                operation(
                    "sufficiency",
                    "blackwell",
                    &[(
                        "request",
                        atlas_sufficiency::SCHEMA_SUFFICIENCY_REQUEST,
                        "declared source and target channels + LP settings (+ optional tau_steps); no payload read",
                    )],
                    (
                        "order",
                        atlas_sufficiency::SCHEMA_SUFFICIENCY_BLACKWELL,
                        "Blackwell dominance verdict / explicit kernel / Farkas certificate / Le Cam interval",
                    ),
                    true,
                    None,
                ),
                operation(
                    "sufficiency",
                    "fano",
                    &[(
                        "request",
                        atlas_sufficiency::SCHEMA_SUFFICIENCY_REQUEST,
                        "declared channel + prior + decision problem (0-1 loss by default); no payload read",
                    )],
                    (
                        "bound",
                        atlas_sufficiency::SCHEMA_SUFFICIENCY_FANO,
                        "mutual information / Bayes error / Fano lower bound with vacuity flag",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading distribution or channel payloads".into(),
                "estimating a distribution from samples".into(),
                "inventing a distribution the caller did not declare".into(),
                "relaxing an infeasible Blackwell LP into a feasible one".into(),
                "giving an order without a certificate".into(),
                "re-normalizing a distribution that violates the declared tolerance".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 SufficiencyError 的三态语义映射到组件协议状态。
fn status_of(error: &SufficiencyError) -> ResultStatus {
    match error {
        SufficiencyError::Missing(_) => ResultStatus::NeedsInput,
        SufficiencyError::Undetermined(_) => ResultStatus::Undetermined,
        SufficiencyError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &SufficiencyError) -> &'static str {
    match error {
        SufficiencyError::Missing(_) => "sufficiency_input_missing",
        SufficiencyError::Undetermined(_) => "sufficiency_undetermined",
        SufficiencyError::NeedsBackend(_) => "sufficiency_backend_required",
    }
}

/// 把 [`SufficiencyError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: SufficiencyError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared distribution/channel/tolerance field or complete the named backend",
    )
}

/// Invoke one sufficiency operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    let request = match parse::<SufficiencyRequest>(operation, inputs, "request") {
        Ok(request) => request,
        Err(result) => return result,
    };
    let expected = match operation.id.as_str() {
        "sufficiency.dpi" => "dpi",
        "sufficiency.blackwell" => "blackwell",
        "sufficiency.fano" => "fano",
        other => {
            return failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                "operation",
                format!("unknown sufficiency operation {other}"),
                "use a declared sufficiency operation",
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
    match expected {
        "dpi" => match evaluate_dpi(&request) {
            Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
            Err(error) => failure_of(operation, error),
        },
        "blackwell" => match evaluate_blackwell(&request) {
            Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
            Err(error) => failure_of(operation, error),
        },
        "fano" => match evaluate_fano(&request) {
            Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
            Err(error) => failure_of(operation, error),
        },
        _ => unreachable!(),
    }
}

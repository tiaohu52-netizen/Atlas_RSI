//! 静态分析与抽象解释组件（K 系列 K52 裁决接入）。
//!
//! K52 的裁决是 `组件`：87 个候选里唯一的新增组件。对象是「给定显式控制流图与抽象域，
//! 抽象解释的可达性过近似与不动点迭代能否闭式给出」。
//!
//! 边界：本组件不读任何 payload，不加载任何模型，不执行静态分析器。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_analysis::{evaluate_analysis, AnalysisError, AnalysisRequest};
use serde_json::json;
use std::collections::BTreeMap;

/// 静态分析与抽象解释组件（K52 接入；纯算术，不读 payload）。
pub struct AnalysisComponents;

impl ComponentAdapter for AnalysisComponents {
    fn component(&self) -> Component {
        Component {
            id: "analysis".into(),
            version: "1".into(),
            operations: vec![operation(
                "analysis",
                "abstract_interpretation",
                &[(
                    "request",
                    atlas_analysis::SCHEMA_ANALYSIS_REQUEST,
                    "CFG 抽象状态数 + 转移数；不读 payload",
                )],
                (
                    "bound",
                    atlas_analysis::SCHEMA_ANALYSIS,
                    "不动点迭代次数上界 / 终止性判定 / 状态",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "running a static analyzer".into(),
                "inventing a widening operator without a declared abstract domain".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把三态语义映射到组件协议状态。
fn status_of(error: &AnalysisError) -> ResultStatus {
    match error {
        AnalysisError::Missing(_) => ResultStatus::NeedsInput,
        AnalysisError::Undetermined(_) => ResultStatus::Undetermined,
        AnalysisError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &AnalysisError) -> &'static str {
    match error {
        AnalysisError::Missing(_) => "analysis_input_missing",
        AnalysisError::Undetermined(_) => "analysis_undetermined",
        AnalysisError::NeedsBackend(_) => "analysis_backend_required",
    }
}

fn failure_of(operation: &Operation, error: AnalysisError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared CFG/abstract-domain field or complete the named backend",
    )
}

/// Invoke one analysis operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "analysis.abstract_interpretation" => {
            let request = match parse::<AnalysisRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_analysis(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown analysis operation {}", operation.id),
            "use a declared analysis operation",
        ),
    }
}

//! 实现等价性与差分/变形测试算术（K 系列 K6 裁决接入）。
//!
//! K6 的裁决是 `schema`：判定侧有码、生产侧无人；K6 生产 `reference` 与分歧证据。
//! 本 adapter 把五份 kind 接成两个可调用端口，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读 safetensors/GGUF payload，不加载任何模型，不执行前向/反向，
//! 也**不执行**两条实现路径（执行是 `needs_backend`）。输入是已给定的显式输出集
//! `{(A_i, b_i, x_p,i, x_q,i)}` 与阈值声明；实测运行时间 / 两条路径输出 ⇒ `needs_backend`。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_equivalence::equivalence::CoverageRequest;
use atlas_equivalence::{
    evaluate_coverage_request, evaluate_divergence, EquivalenceError, ImplementationEquivalence,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 实现等价性组件（K6 接入；纯算术，不执行两条实现路径）。
pub struct EquivalenceComponents;

impl ComponentAdapter for EquivalenceComponents {
    fn component(&self) -> Component {
        Component {
            id: "equivalence".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "equivalence",
                    "divergence",
                    &[(
                        "declaration",
                        atlas_equivalence::SCHEMA_IMPLEMENTATION_EQUIVALENCE,
                        "等价性声明：定义 + 两条路径 + 显式输入集 + 阈值；不读 payload",
                    )],
                    (
                        "measurement",
                        atlas_equivalence::SCHEMA_DIVERGENCE_MEASUREMENT,
                        "fd / fe / η 序列、归因、bootstrap CI、符号检验、等价判定",
                    ),
                    true,
                    None,
                ),
                operation(
                    "equivalence",
                    "coverage",
                    &[(
                        "request",
                        atlas_equivalence::SCHEMA_COVERAGE_REQUEST,
                        "变形覆盖请求：区域 / 关系 / 已覆盖对 / 缺对 / 关系偏差",
                    )],
                    (
                        "coverage",
                        atlas_equivalence::SCHEMA_METAMORPHIC_COVERAGE,
                        "覆盖比 / 缺失区域对 / 关系偏差 / 状态",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "executing either implementation path".into(),
                "selecting an execution backend".into(),
                "claiming equivalence without a declared margin".into(),
                "claiming a divergence cause without an attribution rule".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把三态语义映射到组件协议状态。
fn status_of(error: &EquivalenceError) -> ResultStatus {
    match error {
        EquivalenceError::Missing(_) => ResultStatus::NeedsInput,
        EquivalenceError::Undetermined(_) => ResultStatus::Undetermined,
        EquivalenceError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &EquivalenceError) -> &'static str {
    match error {
        EquivalenceError::Missing(_) => "equivalence_input_missing",
        EquivalenceError::Undetermined(_) => "equivalence_undetermined",
        EquivalenceError::NeedsBackend(_) => "equivalence_backend_required",
    }
}

/// 把 [`EquivalenceError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: EquivalenceError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "declaration",
        error.reason(),
        "supply the declared input set / margin / condition manifest or complete the named backend",
    )
}

/// 解析等价性声明。
fn parse_declaration(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<ImplementationEquivalence, OperationResult> {
    parse::<ImplementationEquivalence>(operation, inputs, "declaration")
}

/// 解析覆盖请求。
fn parse_coverage(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<CoverageRequest, OperationResult> {
    parse::<CoverageRequest>(operation, inputs, "request")
}

/// Invoke one equivalence operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "equivalence.divergence" => {
            let declaration = match parse_declaration(operation, inputs) {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            match evaluate_divergence(&declaration) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "equivalence.coverage" => {
            let request = match parse_coverage(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_coverage_request(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown equivalence operation {}", operation.id),
            "use a declared equivalence operation",
        ),
    }
}

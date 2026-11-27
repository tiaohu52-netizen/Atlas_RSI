//! 图拉普拉斯谱、Fiedler 向量、Cheeger 界与空模型参照（M 系列 M16 裁决接入）。
//!
//! M16 的裁决是 `组件`：对象是「给定调用方声明的一张图，拉普拉斯谱、代数连通度、
//! Fiedler 向量、Cheeger 双向界与『这个谱结构相对空模型是否显著』能否被结构化地求出」。
//! 本 adapter 把三份 operation 接成可调用端口，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何图 payload，不加载任何模型，不读层名、模块类型或架构词汇。
//! **不实现通用特征值求解器**：`spectrum.fiedler` 只在声明闭式图族时给精确解，
//! 否则用专门的 λ₂ 幂迭代+deflation；预算内不收敛 ⇒ `needs_backend`。
//! 有向图未声明 symmetrization ⇒ `undetermined`；谱相同绝不出「同构」结论。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_spectrum::{
    evaluate_cheeger, evaluate_fiedler, evaluate_laplacian, SpectrumError, SpectrumRequest,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 谱方法组件（M16 接入；纯图论，不推断同构）。
pub struct SpectrumComponents;

impl ComponentAdapter for SpectrumComponents {
    fn component(&self) -> Component {
        Component {
            id: "spectrum".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "spectrum",
                    "laplacian",
                    &[(
                        "request",
                        atlas_spectrum::SCHEMA_SPECTRUM_REQUEST,
                        "declared graph (node ids + weighted directed/undirected edges) + laplacian convention + symmetrization; no payload read",
                    )],
                    (
                        "laplacian",
                        atlas_spectrum::SCHEMA_SPECTRUM_LAPLACIAN,
                        "L = D - W / I - D^{-1/2} W D^{-1/2} + degrees / volume / components / unit",
                    ),
                    true,
                    None,
                ),
                operation(
                    "spectrum",
                    "fiedler",
                    &[(
                        "request",
                        atlas_spectrum::SCHEMA_SPECTRUM_REQUEST,
                        "declared graph + convention + optional closed-form family / power-iteration numerics + optional null-model reference; no payload read",
                    )],
                    (
                        "fiedler",
                        atlas_spectrum::SCHEMA_SPECTRUM_FIEDLER,
                        "algebraic connectivity lambda2 / Fiedler vector when simple / residual / null-model significance",
                    ),
                    true,
                    None,
                ),
                operation(
                    "spectrum",
                    "cheeger",
                    &[(
                        "request",
                        atlas_spectrum::SCHEMA_SPECTRUM_REQUEST,
                        "declared graph + bracket kind (chung_normalized / mohar_combinatorial) + subset enumeration budget; no payload read",
                    )],
                    (
                        "cheeger",
                        atlas_spectrum::SCHEMA_SPECTRUM_CHEEGER,
                        "conductance h / two-sided bound h^2/2 <= lambda2 <= 2h / partition / budget facts",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading graph or tensor payloads".into(),
                "reading layer names, module types or architecture vocabulary".into(),
                "inferring isomorphism from a shared spectrum".into(),
                "defaulting a symmetrization the caller did not declare".into(),
                "implementing a general eigenvalue solver".into(),
                "declaring significance without a declared null-model reference".into(),
                "treating a cospectral graph as the same object".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 SpectrumError 的三态语义映射到组件协议状态。
fn status_of(error: &SpectrumError) -> ResultStatus {
    match error {
        SpectrumError::Missing(_) => ResultStatus::NeedsInput,
        SpectrumError::Undetermined(_) => ResultStatus::Undetermined,
        SpectrumError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &SpectrumError) -> &'static str {
    match error {
        SpectrumError::Missing(_) => "spectrum_input_missing",
        SpectrumError::Undetermined(_) => "spectrum_undetermined",
        SpectrumError::NeedsBackend(_) => "spectrum_backend_required",
    }
}

/// 把 [`SpectrumError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: SpectrumError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared graph/convention/numerics field or complete the named backend",
    )
}

/// Invoke one spectrum operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    let request = match parse::<SpectrumRequest>(operation, inputs, "request") {
        Ok(request) => request,
        Err(result) => return result,
    };
    match operation.id.as_str() {
        "spectrum.laplacian" => match evaluate_laplacian(&request) {
            Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
            Err(error) => failure_of(operation, error),
        },
        "spectrum.fiedler" => match evaluate_fiedler(&request) {
            Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
            Err(error) => failure_of(operation, error),
        },
        "spectrum.cheeger" => match evaluate_cheeger(&request) {
            Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
            Err(error) => failure_of(operation, error),
        },
        other => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown spectrum operation {other}"),
            "use a declared spectrum operation",
        ),
    }
}

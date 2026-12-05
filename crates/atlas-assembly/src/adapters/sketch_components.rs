//! 随机降维复杂度的组件接入（K 系列 K41 裁决接入）。
//!
//! K41 的裁决是 `边`：operation `lowrank.sketch_complexity` 落在既有 `lowrank` 组件内，
//! 与 K2/K12/K32 等同组件。本 adapter 声明该 operation，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何 payload，不加载任何模型，不执行任何采样或矩阵分解。真实矩阵
//! ⇒ `needs_backend`。与 **K12** `lowrank.randnla`（HMT 概率界）划界：本组件是 JL 目标
//! 维数与随机 SVD 样本量的复杂度算术。
//!
//! 注册语义：`lowrank` 组件由既有 [`LowrankComponents`] 声明，而
//! [`crate::discovery::catalog::Catalog`] 在重新注册一个 owner 时会整组替换其路由。本 adapter
//! 因此复用既有声明并追加 `lowrank.sketch_complexity`，使注册后既有 lowrank 路由不丢失；
//! 未识别的 operation 交回既有 lowrank adapter 处理。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_sketch::{evaluate_sketch_complexity, SketchComplexityError, SketchComplexityRequest};
use serde_json::json;
use std::collections::BTreeMap;

/// 草图复杂度组件（K41 接入；纯算术，不读 payload）。
pub struct SketchComponents;

impl ComponentAdapter for SketchComponents {
    fn component(&self) -> Component {
        // 复用既有 lowrank 声明并追加本 operation，避免整组替换时丢失 K2/K12/K32 路由。
        let mut component = crate::adapters::lowrank_components::LowrankComponents.component();
        component.operations.push(operation(
            "lowrank",
            "sketch_complexity",
            &[(
                "request",
                atlas_sketch::SCHEMA_SKETCH_COMPLEXITY_REQUEST,
                "n + epsilon + delta + target rank k + oversampling p; no payload read",
            )],
            (
                "complexity",
                atlas_sketch::SCHEMA_SKETCH_COMPLEXITY,
                "JL target dimension (Achlioptas) + delta-aware dimension + random SVD sample size k+p",
            ),
            true,
            None,
        ));
        component.non_authorities.push(
            "claiming a failure probability without the JL union bound".into(),
        );
        component
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 K41 的三态语义映射到组件协议状态。
fn sketch_status_of(error: &SketchComplexityError) -> ResultStatus {
    match error {
        SketchComplexityError::Missing(_) => ResultStatus::NeedsInput,
        SketchComplexityError::Undetermined(_) => ResultStatus::Undetermined,
        SketchComplexityError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn sketch_code_of(error: &SketchComplexityError) -> &'static str {
    match error {
        SketchComplexityError::Missing(_) => "sketch_input_missing",
        SketchComplexityError::Undetermined(_) => "sketch_undetermined",
        SketchComplexityError::NeedsBackend(_) => "sketch_backend_required",
    }
}

/// 把 [`SketchComplexityError`] 变成带原因与解锁条件的失败结果。
fn sketch_failure_of(operation: &Operation, error: SketchComplexityError) -> OperationResult {
    failure(
        operation,
        sketch_status_of(&error),
        sketch_code_of(&error),
        "request",
        error.reason(),
        "supply the declared n/epsilon/delta/k/p field or complete the named backend",
    )
}

/// Invoke one lowrank.sketch_complexity operation; other lowrank operations fall
/// through to the existing lowrank adapter so the shared component keeps its full route set.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "lowrank.sketch_complexity" => {
            let request = match parse::<SketchComplexityRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_sketch_complexity(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => sketch_failure_of(operation, error),
            }
        }
        _ => crate::adapters::lowrank_components::invoke(operation, inputs),
    }
}

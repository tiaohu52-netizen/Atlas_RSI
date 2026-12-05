//! Krylov 谱收敛界的组件接入（K 系列 K39 裁决接入）。
//!
//! K39 的裁决是 `边`：operation `compute.krylov_convergence` 落在既有 `compute` 组件内，
//! 与 K1/K10/K18 等同组件。本 adapter 声明该 operation，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何 payload，不加载任何模型，不执行迭代或矩阵-向量乘。真实矩阵谱
//! ⇒ `needs_backend`。**GMRES 无通用闭式界**（Greenbaum）：本组件对 GMRES 一律如实
//! `undetermined`，不用 CG 率冒充。
//!
//! 注册语义：`compute` 组件由既有 [`CoreComponents`] 声明，而
//! [`crate::discovery::catalog::Catalog`] 在重新注册一个 owner 时会整组替换其路由。本 adapter
//! 因此复用既有声明并追加 `compute.krylov_convergence`，使注册后既有 compute 路由不丢失；
//! 未识别的 operation 交回既有 core adapter 处理。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_krylov::{evaluate_krylov, KrylovError, KrylovRequest};
use serde_json::json;
use std::collections::BTreeMap;

/// Krylov 收敛组件（K39 接入；纯算术，不读 payload）。
pub struct KrylovComponents;

impl ComponentAdapter for KrylovComponents {
    fn component(&self) -> Component {
        // 复用既有 compute 声明并追加本 operation，避免整组替换时丢失 K1/K10/K18 路由。
        let mut component = crate::adapters::core_components::CoreComponents.component();
        component.id = "compute".into();
        component.operations.push(operation(
            "compute",
            "krylov_convergence",
            &[(
                "request",
                atlas_krylov::SCHEMA_KRYLOV_CONVERGENCE_REQUEST,
                "method (cg/gmres) + condition number kappa + iteration count k; no payload read",
            )],
            (
                "convergence",
                atlas_krylov::SCHEMA_KRYLOV_CONVERGENCE,
                "CG convergence factor and A-norm error bound; GMRES honestly undetermined",
            ),
            true,
            None,
        ));
        component
            .non_authorities
            .push("claiming a closed-form GMRES bound from kappa alone".into());
        component
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 K39 的三态语义映射到组件协议状态。
fn krylov_status_of(error: &KrylovError) -> ResultStatus {
    match error {
        KrylovError::Missing(_) => ResultStatus::NeedsInput,
        KrylovError::Undetermined(_) => ResultStatus::Undetermined,
        KrylovError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn krylov_code_of(error: &KrylovError) -> &'static str {
    match error {
        KrylovError::Missing(_) => "krylov_input_missing",
        KrylovError::Undetermined(_) => "krylov_undetermined",
        KrylovError::NeedsBackend(_) => "krylov_backend_required",
    }
}

/// 把 [`KrylovError`] 变成带原因与解锁条件的失败结果。
fn krylov_failure_of(operation: &Operation, error: KrylovError) -> OperationResult {
    failure(
        operation,
        krylov_status_of(&error),
        krylov_code_of(&error),
        "request",
        error.reason(),
        "supply the declared kappa/k field or complete the named backend",
    )
}

/// Invoke one compute.krylov_convergence operation; other compute operations fall
/// through to the existing core adapter so the shared component keeps its full route set.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "compute.krylov_convergence" => {
            let request = match parse::<KrylovRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_krylov(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => krylov_failure_of(operation, error),
            }
        }
        _ => crate::adapters::core_components::invoke(operation, inputs),
    }
}

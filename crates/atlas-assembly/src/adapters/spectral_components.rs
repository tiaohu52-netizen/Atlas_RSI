//! 解析谱参照与观测谱偏离判定（K 系列 K9 裁决接入）。
//!
//! K9 的裁决是 `schema`：解析参照分布是公式数据，`reference` 槽与 `uncertainty` 槽的
//! estimator 词表扩张。本 adapter 把两份 kind 接成可调用端口，并把三态语义
//! （`missing` / `undetermined` / `needs_backend`）如实映射到组件协议状态。
//!
//! 边界：本组件不读任何矩阵 payload，不加载任何模型。观测谱由调用方显式供给
//! （真实模型场景需 L1 `weights.spectrum` 生产，本组件不补那一步）。
//! `prescribe.null_band` 聚合的是经验 run 级 fitness band，与本组件的解析谱参照
//! estimator 不同（`analytic_null_model` vs 经验），不可混（建边四条件之 4）。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_spectral::deviation::DeviationRequest;
use atlas_spectral::reference::ReferenceRequest;
use atlas_spectral::{evaluate_deviation, evaluate_reference, SpectralError};
use serde_json::json;
use atlas_matfun::{evaluate_matfun, MatFunError, MatFunRequest};
use std::collections::BTreeMap;

/// 解析谱参照组件（K9 接入；纯算术，不加载模型）。
pub struct SpectralComponents;

impl ComponentAdapter for SpectralComponents {
    fn component(&self) -> Component {
        Component {
            id: "spectral".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "spectral",
                    "reference",
                    &[(
                        "request",
                        atlas_spectral::SCHEMA_SPECTRAL_REFERENCE_REQUEST,
                        "维度比 gamma / 方差 sigma2 / 总体谱与矩条件声明；不读 payload",
                    )],
                    (
                        "reference",
                        atlas_spectral::SCHEMA_SPECTRAL_REFERENCE,
                        "MP 解析参照：支撑 / 0 处原子 / 闭式矩 / 状态与 provenance",
                    ),
                    true,
                    None,
                ),
                operation(
                    "spectral",
                    "deviation",
                    &[(
                        "request",
                        atlas_spectral::SCHEMA_SPECTRAL_DEVIATION_REQUEST,
                        "解析参照 + 显式观测谱 + 统计量种类 + 空模型标定",
                    )],
                    (
                        "deviation",
                        atlas_spectral::SCHEMA_SPECTRAL_DEVIATION,
                        "KS / 二阶矩 z / BBP 孤点统计量与空模型标定下的 verdict",
                    ),
                    true,
                    None,
                ),
                // K11 接入（裁决 `边`）：特征值条件数 / 伪谱 / 非正规性。
                operation(
                    "spectral",
                    "eigen_condition",
                    &[(
                        "request",
                        atlas_eig::SCHEMA_EIGEN_CONDITION_REQUEST,
                        "explicit matrix + right/left eigenvectors + eigenvalues + perturbation / query point; no payload read",
                    )],
                    (
                        "condition",
                        atlas_eig::SCHEMA_EIGEN_CONDITION,
                        "Wilkinson condition numbers / Bauer-Fike bound / departure from normality / resolvent norm / pseudospectrum membership / power growth",
                    ),
                    true,
                    None,
                ),                // spectral.matrix_function 接入。
                operation(
                    "spectral",
                    "matrix_function",
                    &[(
                        "request",
                        atlas_matfun::SCHEMA_MATFUN_REQUEST,
                        "matrix norm + optional Frechet derivative / function norms + optional eigenvalue real parts; no payload read",
                    )],
                    (
                        "bound",
                        atlas_matfun::SCHEMA_MATFUN,
                        "exp norm bound / condition number / sign Newton convergence domain / imaginary-axis distance",
                    ),
                    true,
                    None,
                ),

            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "forward execution".into(),
                "substituting an empirical null band for the analytic reference".into(),
                "choosing gamma or sigma2 on the caller's behalf".into(),
                "reading a real model eigensystem".into(),
                "mixing the Frobenius and spectral resolvent norms without declaring which".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把三态语义映射到组件协议状态。
fn status_of(error: &SpectralError) -> ResultStatus {
    match error {
        SpectralError::Missing(_) => ResultStatus::NeedsInput,
        SpectralError::Undetermined(_) => ResultStatus::Undetermined,
        SpectralError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &SpectralError) -> &'static str {
    match error {
        SpectralError::Missing(_) => "spectral_input_missing",
        SpectralError::Undetermined(_) => "spectral_undetermined",
        SpectralError::NeedsBackend(_) => "spectral_backend_required",
    }
}

/// 把 [`SpectralError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: SpectralError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared input or complete the named backend",
    )
}

/// 把 K11 的三态语义映射到组件协议状态。
/// 把 MatFunError 的三态语义映射到组件协议状态。
fn matfun_status_of(error: &MatFunError) -> ResultStatus {
    match error {
        MatFunError::Missing(_) => ResultStatus::NeedsInput,
        MatFunError::Undetermined(_) => ResultStatus::Undetermined,
        MatFunError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn matfun_code_of(error: &MatFunError) -> &'static str {
    match error {
        MatFunError::Missing(_) => "matfun_input_missing",
        MatFunError::Undetermined(_) => "matfun_undetermined",
        MatFunError::NeedsBackend(_) => "matfun_backend_required",
    }
}

/// 把 [`MatFunError`] 变成带原因与解锁条件的失败结果。
fn matfun_failure_of(operation: &Operation, error: MatFunError) -> OperationResult {
    failure(
        operation,
        matfun_status_of(&error),
        matfun_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn eig_failure_of(operation: &Operation, error: atlas_eig::EigError) -> OperationResult {
    let (status, code) = match &error {
        atlas_eig::EigError::Missing(_) => (ResultStatus::NeedsInput, "spectral_input_missing"),
        atlas_eig::EigError::Undetermined(_) => (ResultStatus::Undetermined, "spectral_undetermined"),
        atlas_eig::EigError::NeedsBackend(_) => (ResultStatus::NeedsComponent, "spectral_backend_required"),
    };
    failure(
        operation,
        status,
        code,
        "request",
        error.reason(),
        "supply the declared eigensystem field or complete the named backend",
    )
}

/// Invoke one spectral operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "spectral.reference" => {
            let request = match parse::<ReferenceRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_reference(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "spectral.deviation" => {
            let request = match parse::<DeviationRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_deviation(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "spectral.eigen_condition" => {
            let request = match parse::<atlas_eig::EigenConditionRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match atlas_eig::evaluate_eigen_condition(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => eig_failure_of(operation, error),
            }
        }
        "spectral.matrix_function" => {
            let request = match parse::<MatFunRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_matfun(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => matfun_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown spectral operation {}", operation.id),
            "use a declared spectral operation",
        ),
    }
}

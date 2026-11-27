//! 优化器离散动力系统分析（K 系列 K7 裁决接入）。
//!
//! K7 的裁决是 `schema`：更新规则线性化递推 → 谱半径 / Jury 条件 → 收敛率与稳定区域。
//! 本 adapter 把四份 kind 接成可调用端口，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何矩阵 payload，不加载任何模型，不执行训练。
//! 真实曲率谱需 L4（梯度面）/ L5（训练面）的训练侧测量（`needs_backend`）。
//! `μ ≤ 0` ⇒ `undetermined(singular_H)`；`ηλ` 落在临界边界上 ⇒ `marginal`（不报"稳定"）。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_optimizer::optimizer::CurvatureSpectrum;
use atlas_optimizer::{
    evaluate_adam_precondition, evaluate_convergence_rate, evaluate_update_stability,
    OptimizerError,
};
use serde_json::json;
use std::collections::BTreeMap;
use atlas_stationary::{evaluate_stationary, StationaryError, StationaryRequest};

/// 优化器动力学组件（K7 接入；纯算术，不加载模型、不执行训练）。
pub struct OptimizerComponents;

impl ComponentAdapter for OptimizerComponents {
    fn component(&self) -> Component {
        Component {
            id: "optimizer".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "optimizer",
                    "stability",
                    &[(
                        "spectrum",
                        atlas_optimizer::SCHEMA_CURVATURE_SPECTRUM,
                        "曲率谱 / 区间声明 + 更新参数；不读 payload",
                    )],
                    (
                        "stability",
                        atlas_optimizer::SCHEMA_UPDATE_STABILITY,
                        "稳定域判定 / 临界标记 / Jury 条件 / 状态",
                    ),
                    true,
                    None,
                ),
                operation(
                    "optimizer",
                    "rate",
                    &[(
                        "spectrum",
                        atlas_optimizer::SCHEMA_CURVATURE_SPECTRUM,
                        "曲率谱 / 区间声明 + 更新参数；不读 payload",
                    )],
                    (
                        "rate",
                        atlas_optimizer::SCHEMA_CONVERGENCE_RATE,
                        "谱半径 / 步长窗口 / 最优参数 / 状态",
                    ),
                    true,
                    None,
                ),
                operation(
                    "optimizer",
                    "precondition",
                    &[(
                        "spectrum",
                        atlas_optimizer::SCHEMA_CURVATURE_SPECTRUM,
                        "曲率谱 / 区间声明 + Adam 参数；不读 payload",
                    )],
                    (
                        "precondition",
                        atlas_optimizer::SCHEMA_ADAM_PRECONDITION,
                        "有效增益曲线 / 有效条件数 / 噪声球半径 / 原点稳定性",
                    ),
                    true,
                    None,
                ),                // K87 接入。
                operation(
                    "optimizer",
                    "stationary_point_bound",
                    &[(
                        "request",
                        atlas_stationary::SCHEMA_STATIONARY_REQUEST,
                        "n + epsilon + optional convex flag; no payload read",
                    )],
                    (
                        "bound",
                        atlas_stationary::SCHEMA_STATIONARY,
                        "stationary-point bound"
                    ),
                    true,
                    None,
                ),

            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "training or updating parameters".into(),
                "choosing an optimizer or learning rate on the caller's behalf".into(),
                "claiming an analytical prediction is a measured trajectory".into(),
                "extrapolating quadratic-model conclusions to non-quadratic objects".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把三态语义映射到组件协议状态。
/// 把 StationaryError 的三态语义映射到组件协议状态。
fn stationary_status_of(error: &StationaryError) -> ResultStatus {
    match error {
        StationaryError::Missing(_) => ResultStatus::NeedsInput,
        StationaryError::Undetermined(_) => ResultStatus::Undetermined,
        StationaryError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn stationary_code_of(error: &StationaryError) -> &'static str {
    match error {
        StationaryError::Missing(_) => "stationary_input_missing",
        StationaryError::Undetermined(_) => "stationary_undetermined",
        StationaryError::NeedsBackend(_) => "stationary_backend_required",
    }
}

/// 把 [`StationaryError`] 变成带原因与解锁条件的失败结果。
fn stationary_failure_of(operation: &Operation, error: StationaryError) -> OperationResult {
    failure(
        operation,
        stationary_status_of(&error),
        stationary_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn status_of(error: &OptimizerError) -> ResultStatus {
    match error {
        OptimizerError::Missing(_) => ResultStatus::NeedsInput,
        OptimizerError::Undetermined(_) => ResultStatus::Undetermined,
        OptimizerError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &OptimizerError) -> &'static str {
    match error {
        OptimizerError::Missing(_) => "optimizer_input_missing",
        OptimizerError::Undetermined(_) => "optimizer_undetermined",
        OptimizerError::NeedsBackend(_) => "optimizer_backend_required",
    }
}

/// 把 [`OptimizerError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: OptimizerError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "spectrum",
        error.reason(),
        "supply the declared spectrum and parameters, or complete the named backend",
    )
}

/// 解析曲率谱声明（三个 operation 共用）。
fn parse_spectrum(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> Result<CurvatureSpectrum, OperationResult> {
    parse::<CurvatureSpectrum>(operation, inputs, "spectrum")
}

/// Invoke one optimizer operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "optimizer.stability" => {
            let spectrum = match parse_spectrum(operation, inputs) {
                Ok(spectrum) => spectrum,
                Err(result) => return result,
            };
            match evaluate_update_stability(&spectrum) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "optimizer.rate" => {
            let spectrum = match parse_spectrum(operation, inputs) {
                Ok(spectrum) => spectrum,
                Err(result) => return result,
            };
            match evaluate_convergence_rate(&spectrum) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "optimizer.precondition" => {
            let spectrum = match parse_spectrum(operation, inputs) {
                Ok(spectrum) => spectrum,
                Err(result) => return result,
            };
            match evaluate_adam_precondition(&spectrum) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "optimizer.stationary_point_bound" => {
            let request = match parse::<StationaryRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_stationary(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => stationary_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown optimizer operation {}", operation.id),
            "use a declared optimizer operation",
        ),
    }
}

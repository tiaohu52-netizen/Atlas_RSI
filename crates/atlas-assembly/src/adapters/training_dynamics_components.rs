//! 训练动力学只读反映（X 系列 X4 接入）。
//!
//! X4 的对象是**一次训练运行的已测轨迹**（外部证据产物）。本 adapter 把四份
//! operation 接成可调用端口：`training_dynamics.grok_lag` /
//! `training_dynamics.stability_track` / `training_dynamics.collapse` /
//! `training_dynamics.spectral_summary`，全部 `@effect=read`。
//!
//! 边界：本组件不读任何矩阵 payload，不加载任何模型，不执行前向/反向，绝不训练或
//! 更新参数。真实模型 L4/L5 轨迹采集 ⇒ `needs_backend`。所有阈值（τ、ε_band）、
//! η、K、d 都是显式输入；`2/η` 是 quadratic GD 的解析参照，不是经验阈值。
//!
//! 读数恒含四元组 `(status, reason?, reference?, uncertainty?, provenance)`：
//! 缺事实 ⇒ `missing`，不可识别 / 无参照 ⇒ `undetermined`，网格错位 / 估计器不混 ⇒
//! `incomparable`，缺 L4/L5 实测后端 ⇒ `needs_backend`。这些降级状态**在读数内**
//! 如实携带（含已算出的部分结果），不折叠成协议错误，也不补 0。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_training_dynamics::training_dynamics::{
    evaluate_training_dynamics, TrainingDynamicsError, TrainingDynamicsRequest,
};
use atlas_training_dynamics::{SCHEMA_TRAINING_DYNAMICS, SCHEMA_TRAINING_DYNAMICS_REQUEST};
use serde_json::json;
use std::collections::BTreeMap;

/// 训练动力学组件（X4 接入；纯算术，不训练、不加载模型、只消费已测轨迹）。
pub struct TrainingDynamicsComponents;

impl ComponentAdapter for TrainingDynamicsComponents {
    fn component(&self) -> Component {
        Component {
            id: "training_dynamics".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "training_dynamics",
                    "grok_lag",
                    &[(
                        "request",
                        SCHEMA_TRAINING_DYNAMICS_REQUEST,
                        "train/test metric trajectory + explicit tau_train/tau_test; consumes measured values only",
                    )],
                    (
                        "reading",
                        SCHEMA_TRAINING_DYNAMICS,
                        "t_train / t_test / lag + four-tuple; missing test => missing; never crosses => undetermined; grid mismatch => incomparable",
                    ),
                    true,
                    None,
                ),
                operation(
                    "training_dynamics",
                    "stability_track",
                    &[(
                        "request",
                        SCHEMA_TRAINING_DYNAMICS_REQUEST,
                        "lambda_max[t] + eta[t] + explicit eps_band + optional loss; consumes measured values only",
                    )],
                    (
                        "reading",
                        SCHEMA_TRAINING_DYNAMICS,
                        "frac_above / frac_near / max_ratio / loss_increases / gd_verdict vs quadratic 2/eta reference; loss decrease alone is not EoS evidence",
                    ),
                    true,
                    None,
                ),
                operation(
                    "training_dynamics",
                    "collapse",
                    &[(
                        "request",
                        SCHEMA_TRAINING_DYNAMICS_REQUEST,
                        "K x d class means + within-class covariance trace; consumes measured values only",
                    )],
                    (
                        "reading",
                        SCHEMA_TRAINING_DYNAMICS,
                        "nc1_trace_ratio proxy (NOT Papyan NC1) / nc2_err / max_cos_dev vs simplex ETF; d<K-1 or degenerate Sigma_B => undetermined",
                    ),
                    true,
                    None,
                ),
                operation(
                    "training_dynamics",
                    "spectral_summary",
                    &[(
                        "request",
                        SCHEMA_TRAINING_DYNAMICS_REQUEST,
                        "top-eigenvalue trajectory + declared estimator; consumes measured values only",
                    )],
                    (
                        "reading",
                        SCHEMA_TRAINING_DYNAMICS,
                        "lambda_top_last / lambda_top_max / drift; undeclared estimator => undetermined; empty trajectory => missing",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "training or updating parameters".into(),
                "loading model weights".into(),
                "executing forward or backward".into(),
                "choosing an optimizer or learning rate on the caller's behalf".into(),
                "early-stopping or taking over training on the caller's behalf".into(),
                "claiming a synthetic trajectory is real model evidence".into(),
                "inferring a training mechanism from correlation".into(),
                "treating loss decrease alone as edge-of-stability evidence".into(),
                "extrapolating quadratic 2/eta conclusions to non-quadratic objects without declared conditions".into(),
                "mixing estimators across checkpoints without declaring them".into(),
                "replacing the trace-ratio proxy with Papyan's exact NC1".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把三态语义映射到组件协议状态。
fn status_of(error: &TrainingDynamicsError) -> ResultStatus {
    match error {
        TrainingDynamicsError::Missing(_) => ResultStatus::NeedsInput,
        TrainingDynamicsError::Undetermined(_) => ResultStatus::Undetermined,
        TrainingDynamicsError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &TrainingDynamicsError) -> &'static str {
    match error {
        TrainingDynamicsError::Missing(_) => "training_dynamics_input_missing",
        TrainingDynamicsError::Undetermined(_) => "training_dynamics_undetermined",
        TrainingDynamicsError::NeedsBackend(_) => "training_dynamics_backend_required",
    }
}

/// 把 [`TrainingDynamicsError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: TrainingDynamicsError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared trajectory field or complete the named backend",
    )
}

/// 从端口 id 取估计量名（`training_dynamics.<name>` → `<name>`）。
fn operation_name(operation: &Operation) -> &str {
    operation
        .id
        .rsplit('.')
        .next()
        .unwrap_or("")
}

/// Invoke one training_dynamics operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "training_dynamics.grok_lag"
        | "training_dynamics.stability_track"
        | "training_dynamics.collapse"
        | "training_dynamics.spectral_summary" => {
            let mut request = match parse::<TrainingDynamicsRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            // 端口选择估计量：请求自报的 operation 由端口覆盖，避免与端口漂移。
            request.operation = operation_name(operation).into();
            match evaluate_training_dynamics(&request) {
                Ok(reading) => crate::adapters::adapter::ready(operation, json!(reading), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown training_dynamics operation {}", operation.id),
            "use a declared training_dynamics operation",
        ),
    }
}

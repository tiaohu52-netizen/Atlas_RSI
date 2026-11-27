//! 归一化与残差流动力学（K 系列 K4 裁决接入）。
//!
//! K4 的裁决是 `边`：每个读数都是声明到既有判据槽的闭式函数。本 adapter 把两份 kind
//! 接成可调用端口，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何矩阵 payload，不加载任何模型，不执行前向/反向。
//! `n_layers` 的真实来源是 `weights.structure`（实测当前 `n_layers=0` ⇒ 对真实模型 `missing`）；
//! 反向梯度方差与真实 `f_l²` 实测 ⇒ `needs_backend`（缺梯度面 L4 / 激活面 L2 实测）。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_normdyn::normdyn::NormDynamics;
use atlas_normdyn::{evaluate_norm_dynamics, NormdynError};
use serde_json::json;
use std::collections::BTreeMap;
use atlas_init::{evaluate_init, InitError, InitRequest};
use atlas_depthsep::{evaluate_depthsep, DepthSepError, DepthSepRequest};
use atlas_actsparsity::{evaluate_actsparsity, ActSparseError, ActSparseRequest};
use atlas_jacspec::{evaluate_jacspec, JacSpecError, JacSpecRequest};

/// 归一化与残差流动力学组件（K4 接入；纯算术，不加载模型）。
pub struct NormdynComponents;

impl ComponentAdapter for NormdynComponents {
    fn component(&self) -> Component {
        Component {
            id: "normdyn".into(),
            version: "1".into(),
            operations: vec![operation(
                "normdyn",
                "recurrence",
                &[(
                    "declaration",
                    atlas_normdyn::SCHEMA_NORM_DYNAMICS,
                    "归一化定义 + 动力学假设声明（L0 对象）；不读 payload",
                )],
                (
                    "recurrence",
                    atlas_normdyn::SCHEMA_RESIDUAL_RECURRENCE,
                    "方差轨迹 / 最终方差 / 相对增量 / 信噪比 / 爆炸深度 / 状态",
                ),
                true,
                None,
            ),
                // K73 接入。
                operation(
                    "normdyn",
                    "initialization_spectrum",
                    &[(
                        "request",
                        atlas_init::SCHEMA_INIT_REQUEST,
                        "fan_in/fan_out; no payload read",
                    )],
                    (
                        "bound",
                        atlas_init::SCHEMA_INIT,
                        "Xavier variance"
                    ),
                    true,
                    None,
                ),
                // K75 接入。
                operation(
                    "normdyn",
                    "depth_separation",
                    &[(
                        "request",
                        atlas_depthsep::SCHEMA_DEPTHSEP_REQUEST,
                        "depth/width; no payload read",
                    )],
                    (
                        "bound",
                        atlas_depthsep::SCHEMA_DEPTHSEP,
                        "depth separation advantage"
                    ),
                    true,
                    None,
                ),
                // K81 接入。
                operation(
                    "normdyn",
                    "activation_sparsity",
                    &[(
                        "request",
                        atlas_actsparsity::SCHEMA_ACTSPARSITY_REQUEST,
                        "activation rate + neurons; no payload read",
                    )],
                    (
                        "bound",
                        atlas_actsparsity::SCHEMA_ACTSPARSITY,
                        "sparsity / dead neuron count"
                    ),
                    true,
                    None,
                ),
                // K82 接入。
                operation(
                    "normdyn",
                    "dynamic_isometry",
                    &[(
                        "request",
                        atlas_jacspec::SCHEMA_JACSPEC_REQUEST,
                        "sigma_max; no payload read",
                    )],
                    (
                        "bound",
                        atlas_jacspec::SCHEMA_JACSPEC,
                        "deviation / isometry verdict"
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "forward execution".into(),
                "backward execution".into(),
                "choosing a normalization scheme or residual scale on the caller's behalf".into(),
                "substituting statistical uncertainty for the deterministic recurrence".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把三态语义映射到组件协议状态。
/// 把 InitError 的三态语义映射到组件协议状态。
fn init_status_of(error: &InitError) -> ResultStatus {
    match error {
        InitError::Missing(_) => ResultStatus::NeedsInput,
        InitError::Undetermined(_) => ResultStatus::Undetermined,
        InitError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn init_code_of(error: &InitError) -> &'static str {
    match error {
        InitError::Missing(_) => "init_input_missing",
        InitError::Undetermined(_) => "init_undetermined",
        InitError::NeedsBackend(_) => "init_backend_required",
    }
}

/// 把 [`InitError`] 变成带原因与解锁条件的失败结果。
fn init_failure_of(operation: &Operation, error: InitError) -> OperationResult {
    failure(
        operation,
        init_status_of(&error),
        init_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 DepthSepError 的三态语义映射到组件协议状态。
fn depthsep_status_of(error: &DepthSepError) -> ResultStatus {
    match error {
        DepthSepError::Missing(_) => ResultStatus::NeedsInput,
        DepthSepError::Undetermined(_) => ResultStatus::Undetermined,
        DepthSepError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn depthsep_code_of(error: &DepthSepError) -> &'static str {
    match error {
        DepthSepError::Missing(_) => "depthsep_input_missing",
        DepthSepError::Undetermined(_) => "depthsep_undetermined",
        DepthSepError::NeedsBackend(_) => "depthsep_backend_required",
    }
}

/// 把 [`DepthSepError`] 变成带原因与解锁条件的失败结果。
fn depthsep_failure_of(operation: &Operation, error: DepthSepError) -> OperationResult {
    failure(
        operation,
        depthsep_status_of(&error),
        depthsep_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 ActSparseError 的三态语义映射到组件协议状态。
fn actsparsity_status_of(error: &ActSparseError) -> ResultStatus {
    match error {
        ActSparseError::Missing(_) => ResultStatus::NeedsInput,
        ActSparseError::Undetermined(_) => ResultStatus::Undetermined,
        ActSparseError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn actsparsity_code_of(error: &ActSparseError) -> &'static str {
    match error {
        ActSparseError::Missing(_) => "actsparsity_input_missing",
        ActSparseError::Undetermined(_) => "actsparsity_undetermined",
        ActSparseError::NeedsBackend(_) => "actsparsity_backend_required",
    }
}

/// 把 [`ActSparseError`] 变成带原因与解锁条件的失败结果。
fn actsparsity_failure_of(operation: &Operation, error: ActSparseError) -> OperationResult {
    failure(
        operation,
        actsparsity_status_of(&error),
        actsparsity_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 JacSpecError 的三态语义映射到组件协议状态。
fn jacspec_status_of(error: &JacSpecError) -> ResultStatus {
    match error {
        JacSpecError::Missing(_) => ResultStatus::NeedsInput,
        JacSpecError::Undetermined(_) => ResultStatus::Undetermined,
        JacSpecError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn jacspec_code_of(error: &JacSpecError) -> &'static str {
    match error {
        JacSpecError::Missing(_) => "jacspec_input_missing",
        JacSpecError::Undetermined(_) => "jacspec_undetermined",
        JacSpecError::NeedsBackend(_) => "jacspec_backend_required",
    }
}

/// 把 [`JacSpecError`] 变成带原因与解锁条件的失败结果。
fn jacspec_failure_of(operation: &Operation, error: JacSpecError) -> OperationResult {
    failure(
        operation,
        jacspec_status_of(&error),
        jacspec_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn status_of(error: &NormdynError) -> ResultStatus {
    match error {
        NormdynError::Missing(_) => ResultStatus::NeedsInput,
        NormdynError::Undetermined(_) => ResultStatus::Undetermined,
        NormdynError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &NormdynError) -> &'static str {
    match error {
        NormdynError::Missing(_) => "normdyn_input_missing",
        NormdynError::Undetermined(_) => "normdyn_undetermined",
        NormdynError::NeedsBackend(_) => "normdyn_backend_required",
    }
}

/// 把 [`NormdynError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: NormdynError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "declaration",
        error.reason(),
        "supply the declared input or complete the named backend",
    )
}

/// Invoke one normdyn operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "normdyn.recurrence" => {
            let declaration = match parse::<NormDynamics>(operation, inputs, "declaration") {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            match evaluate_norm_dynamics(&declaration) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "normdyn.initialization_spectrum" => {
            let request = match parse::<InitRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_init(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => init_failure_of(operation, error),
            }
        }
        "normdyn.depth_separation" => {
            let request = match parse::<DepthSepRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_depthsep(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => depthsep_failure_of(operation, error),
            }
        }
        "normdyn.activation_sparsity" => {
            let request = match parse::<ActSparseRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_actsparsity(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => actsparsity_failure_of(operation, error),
            }
        }
        "normdyn.dynamic_isometry" => {
            let request = match parse::<JacSpecRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_jacspec(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => jacspec_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown normdyn operation {}", operation.id),
            "use a declared normdyn operation",
        ),
    }
}

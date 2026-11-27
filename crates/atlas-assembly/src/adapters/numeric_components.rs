//! 浮点语义与归约可重现性（K 系列 K0 裁决接入）。
//!
//! K0 的裁决是 `schema`：归约误差界公式 + 算术方案可检查条件式，由通用求值器与
//! `uncertainty.declare` 已接受的端口形状承载。本 adapter 把三份 kind 接成可调用端口，
//! 并把三态语义（`missing` / `undetermined` / `needs_backend`）如实映射到组件协议状态。
//!
//! 边界：本组件不读任何矩阵 payload，不加载任何模型。`Σ|x|` 与 `|Σx|` 由调用方显式供给；
//! 真实内核的实际归约树形需执行侧声明或观测（`needs_backend`）。
//! 与统计不确定度（M19 集中不等式/误差预算）estimator 不同，不得混加。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_numeric::numeric::NumericRequest;
use atlas_sde::{evaluate_sde, SdeError, SdeRequest};
use atlas_numeric::{evaluate_numeric, NumericError};
use atlas_lll::{evaluate_lll, LllError, LllRequest};
use atlas_verified::{evaluate_verified, VerifiedError, VerifiedRequest};
use serde_json::json;
use std::collections::BTreeMap;
use atlas_repro::{evaluate_repro, ReproError, ReproRequest};
use atlas_difftest::{evaluate_difftest, DiffTestError, DiffTestRequest};

/// 浮点语义与归约可重现性组件（K0 接入；纯算术，不加载模型）。
pub struct NumericComponents;

impl ComponentAdapter for NumericComponents {
    fn component(&self) -> Component {
        Component {
            id: "numeric".into(),
            version: "1".into(),
            operations: vec![operation(
                "numeric",
                "bound",
                &[(
                    "request",
                    atlas_numeric::SCHEMA_NUMERIC_BOUND_REQUEST,
                    "算术方案声明 + 归约拓扑 + Σ|x| / |Σx| + 可重现条件；不读 payload",
                )],
                (
                    "bound",
                    atlas_numeric::SCHEMA_NUMERIC_BOUND,
                    "深度记账 k / γ_k / 绝对界 / κ / BAD / 证书判定与 provenance",
                ),
                true,
                None,
            ),
                // K22 接入。
                operation(
                    "numeric",
                    "lattice_reduction",
                    &[(
                        "request",
                        atlas_lll::SCHEMA_LLL_REQUEST,
                        "lattice dimension n + optional BKZ request; no payload read",
                    )],
                    (
                        "bound",
                        atlas_lll::SCHEMA_LLL,
                        "LLL approximation factor and orthogonality defect bounds / BKZ honestly undetermined",
                    ),
                    true,
                    None,
                ),
                // K23 接入。
                operation(
                    "numeric",
                    "verified_bound",
                    &[(
                        "request",
                        atlas_verified::SCHEMA_VERIFIED_REQUEST,
                        "residual / A / x / b norms + optional interval radius; no payload read",
                    )],
                    (
                        "bound",
                        atlas_verified::SCHEMA_VERIFIED,
                        "posteriori backward error / verified verdict / interval-kernel honesty flag",
                    ),
                    true,
                    None,
                ),                // K36 接入。
                operation(
                    "numeric",
                    "sde_convergence",
                    &[(
                        "request",
                        atlas_sde::SCHEMA_SDE_REQUEST,
                        "lambda/mu/dt + optional Talay-Tubaro request; no payload read",
                    )],
                    (
                        "bound",
                        atlas_sde::SCHEMA_SDE,
                        "EM/Milstein orders / mean-square factor and stability / Talay-Tubaro honestly undetermined",
                    ),
                    true,
                    None,
                ),
                // K63 接入。
                operation(
                    "numeric",
                    "reproducibility",
                    &[(
                        "request",
                        atlas_repro::SCHEMA_REPRO_REQUEST,
                        "steps + deterministic flag; no payload read",
                    )],
                    (
                        "bound",
                        atlas_repro::SCHEMA_REPRO,
                        "dependency closure / reproducibility verdict"
                    ),
                    true,
                    None,
                ),
                // K66 接入。
                operation(
                    "numeric",
                    "differential_testing_power",
                    &[(
                        "request",
                        atlas_difftest::SCHEMA_DIFFTEST_REQUEST,
                        "delta + p; no payload read",
                    )],
                    (
                        "bound",
                        atlas_difftest::SCHEMA_DIFFTEST,
                        "sample-size leading order"
                    ),
                    true,
                    None,
                ),

            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "forward execution".into(),
                "choosing a dtype or reduction topology on the caller's behalf".into(),
                "substituting statistical uncertainty for the arithmetic component".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把三态语义映射到组件协议状态。
/// 把 LllError 的三态语义映射到组件协议状态。
fn lll_status_of(error: &LllError) -> ResultStatus {
    match error {
        LllError::Missing(_) => ResultStatus::NeedsInput,
        LllError::Undetermined(_) => ResultStatus::Undetermined,
        LllError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn lll_code_of(error: &LllError) -> &'static str {
    match error {
        LllError::Missing(_) => "lll_input_missing",
        LllError::Undetermined(_) => "lll_undetermined",
        LllError::NeedsBackend(_) => "lll_backend_required",
    }
}

/// 把 [`LllError`] 变成带原因与解锁条件的失败结果。
/// 把 VerifiedError 的三态语义映射到组件协议状态。
fn verified_status_of(error: &VerifiedError) -> ResultStatus {
    match error {
        VerifiedError::Missing(_) => ResultStatus::NeedsInput,
        VerifiedError::Undetermined(_) => ResultStatus::Undetermined,
        VerifiedError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn verified_code_of(error: &VerifiedError) -> &'static str {
    match error {
        VerifiedError::Missing(_) => "verified_input_missing",
        VerifiedError::Undetermined(_) => "verified_undetermined",
        VerifiedError::NeedsBackend(_) => "verified_backend_required",
    }
}

/// 把 [`VerifiedError`] 变成带原因与解锁条件的失败结果。
/// 把 SdeError 的三态语义映射到组件协议状态。
fn sde_status_of(error: &SdeError) -> ResultStatus {
    match error {
        SdeError::Missing(_) => ResultStatus::NeedsInput,
        SdeError::Undetermined(_) => ResultStatus::Undetermined,
        SdeError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn sde_code_of(error: &SdeError) -> &'static str {
    match error {
        SdeError::Missing(_) => "sde_input_missing",
        SdeError::Undetermined(_) => "sde_undetermined",
        SdeError::NeedsBackend(_) => "sde_backend_required",
    }
}

/// 把 [`SdeError`] 变成带原因与解锁条件的失败结果。
/// 把 ReproError 的三态语义映射到组件协议状态。
fn repro_status_of(error: &ReproError) -> ResultStatus {
    match error {
        ReproError::Missing(_) => ResultStatus::NeedsInput,
        ReproError::Undetermined(_) => ResultStatus::Undetermined,
        ReproError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn repro_code_of(error: &ReproError) -> &'static str {
    match error {
        ReproError::Missing(_) => "repro_input_missing",
        ReproError::Undetermined(_) => "repro_undetermined",
        ReproError::NeedsBackend(_) => "repro_backend_required",
    }
}

/// 把 [`ReproError`] 变成带原因与解锁条件的失败结果。
/// 把 DiffTestError 的三态语义映射到组件协议状态。
fn difftest_status_of(error: &DiffTestError) -> ResultStatus {
    match error {
        DiffTestError::Missing(_) => ResultStatus::NeedsInput,
        DiffTestError::Undetermined(_) => ResultStatus::Undetermined,
        DiffTestError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn difftest_code_of(error: &DiffTestError) -> &'static str {
    match error {
        DiffTestError::Missing(_) => "difftest_input_missing",
        DiffTestError::Undetermined(_) => "difftest_undetermined",
        DiffTestError::NeedsBackend(_) => "difftest_backend_required",
    }
}

/// 把 [`DiffTestError`] 变成带原因与解锁条件的失败结果。
fn difftest_failure_of(operation: &Operation, error: DiffTestError) -> OperationResult {
    failure(
        operation,
        difftest_status_of(&error),
        difftest_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn repro_failure_of(operation: &Operation, error: ReproError) -> OperationResult {
    failure(
        operation,
        repro_status_of(&error),
        repro_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn sde_failure_of(operation: &Operation, error: SdeError) -> OperationResult {
    failure(
        operation,
        sde_status_of(&error),
        sde_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn verified_failure_of(operation: &Operation, error: VerifiedError) -> OperationResult {
    failure(
        operation,
        verified_status_of(&error),
        verified_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn lll_failure_of(operation: &Operation, error: LllError) -> OperationResult {
    failure(
        operation,
        lll_status_of(&error),
        lll_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn status_of(error: &NumericError) -> ResultStatus {
    match error {
        NumericError::Missing(_) => ResultStatus::NeedsInput,
        NumericError::Undetermined(_) => ResultStatus::Undetermined,
        NumericError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &NumericError) -> &'static str {
    match error {
        NumericError::Missing(_) => "numeric_input_missing",
        NumericError::Undetermined(_) => "numeric_undetermined",
        NumericError::NeedsBackend(_) => "numeric_backend_required",
    }
}

/// 把 [`NumericError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: NumericError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared input or complete the named backend",
    )
}

/// Invoke one numeric operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "numeric.bound" => {
            let request = match parse::<NumericRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_numeric(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "numeric.lattice_reduction" => {
            let request = match parse::<LllRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_lll(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => lll_failure_of(operation, error),
            }
        }
        "numeric.verified_bound" => {
            let request = match parse::<VerifiedRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_verified(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => verified_failure_of(operation, error),
            }
        }
        "numeric.sde_convergence" => {
            let request = match parse::<SdeRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_sde(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => sde_failure_of(operation, error),
            }
        }
        "numeric.reproducibility" => {
            let request = match parse::<ReproRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_repro(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => repro_failure_of(operation, error),
            }
        }
        "numeric.differential_testing_power" => {
            let request = match parse::<DiffTestRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_difftest(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => difftest_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown numeric operation {}", operation.id),
            "use a declared numeric operation",
        ),
    }
}

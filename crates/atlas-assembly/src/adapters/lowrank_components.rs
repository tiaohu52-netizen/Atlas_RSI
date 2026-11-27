//! 低秩近似与扰动理论最优性界（K 系列 K2 裁决接入）。
//!
//! K2 的裁决是 `边`：每个量都是已存在上游（谱）到已存在下游判据槽的闭式函数。
//! 本 adapter 把边产物 kind 接成可调用端口，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何矩阵 payload，不加载任何模型，也不实现 SVD（那是 J1 / 后端的事）。
//! 谱由调用方显式供给（真实模型场景需 L1 `weights.spectrum` 生产）。
//! 与 J1/`weights.spectrum` 的划界：那条产**观测谱**，本组件产**谱的最优性界**。

use crate::adapters::adapter::{
    failure, operation, operation_with_optional, parse, ready, with_constraints, ComponentAdapter,
};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_lowrank::lowrank::LowrankRequest;
use atlas_lowrank::{evaluate_lowrank, LowrankError};
use atlas_randnla::{evaluate_randnla, RandnlaError, RandnlaRequest};
use atlas_csrec::{evaluate_csrec, CsRecError, CsRecRequest};
use atlas_csbound::{evaluate_csbound, CsBoundError, CsBoundRequest};
use serde_json::json;
use atlas_tensorrank::{evaluate_tensorrank, TensorRankError, TensorRankRequest};
use std::collections::BTreeMap;
use atlas_tensorid::{evaluate_tensorid, TensorIdError, TensorIdRequest};

/// 低秩界组件（K2 接入；纯算术，不加载模型）。
pub struct LowrankComponents;

impl ComponentAdapter for LowrankComponents {
    fn component(&self) -> Component {
        // request ∨ (spectrum ∧ params): the explicit request works on its own;
        // otherwise the spectrum and the caller's caliber are both necessary.
        let request_or_spectrum_and_params: &[(&str, &[&str])] = &[
            ("at_least_one", &["request", "spectrum"]),
            ("at_least_one", &["request", "params"]),
        ];
        Component {
            id: "lowrank".into(),
            version: "1".into(),
            operations: vec![with_constraints(
                operation_with_optional(
                    "lowrank",
                    "bound",
                    &[],
                    &[
                        (
                            "spectrum",
                            atlas_weights::schema::SCHEMA_WEIGHT_SPECTRUM,
                            "weights.spectrum 产物；singular_values 装配进请求（降序契约再验）",
                        ),
                        (
                            "params",
                            atlas_lowrank::SCHEMA_LOWRANK_BOUND_PARAMS,
                            "caller-declared norm / rank budget / precision / perturbation bound",
                        ),
                        (
                            "request",
                            atlas_lowrank::SCHEMA_LOWRANK_BOUND_REQUEST,
                            "全量手喂请求（不走 plan 的兼容路径）；与 spectrum+params 二选一",
                        ),
                    ],
                    (
                        "bound",
                        atlas_lowrank::SCHEMA_LOWRANK_BOUND,
                        "EYM 尾部界 / 最小所需秩 / Weyl 秩区间 / Davis–Kahan 子空间判据",
                    ),
                    true,
                    None,
                ),
                request_or_spectrum_and_params,
            ),
            // K12 接入（裁决 `schema`）：随机化范围查找器的概率界（HMT）与 JL 引理。
            // 与 bound 相同：接受显式请求，否则须同时绑定谱与参数。
            with_constraints(
                operation_with_optional(
                    "lowrank",
                    "randnla",
                    &[],
                    &[
                        (
                            "spectrum",
                            atlas_weights::schema::SCHEMA_WEIGHT_SPECTRUM,
                            "weights.spectrum artifact; singular_values feed the request (descending contract re-checked)",
                        ),
                        (
                            "params",
                            atlas_randnla::SCHEMA_RANDNLA_BOUND_PARAMS,
                            "caller-declared k / oversampling / power iterations / JL params",
                        ),
                        (
                            "request",
                            atlas_randnla::SCHEMA_RANDNLA_BOUND_REQUEST,
                            "full hand-fed request (compat path, not plan-wired); mutually exclusive with spectrum+params",
                        ),
                    ],
                    (
                        "bound",
                        atlas_randnla::SCHEMA_RANDNLA_BOUND,
                        "deterministic Eckart-Young tail / HMT probabilistic bound / price of randomness / spectral-gap power factor / JL failure probability",
                    ),
                    true,
                    None,
                ),
                request_or_spectrum_and_params,
            ),
            // K32 接入（裁决 `schema`）：压缩感知的互相干 / 唯一性界 / RIP 充分条件。
            operation(
                "lowrank",
                "sparse_recovery",
                &[(
                    "request",
                    atlas_csrec::SCHEMA_CSREC_REQUEST,
                    "explicit sensing matrix + optional k / declared delta_2k / compute_rip / request_dt; no payload read",
                )],
                (
                    "condition",
                    atlas_csrec::SCHEMA_CSREC,
                    "mutual coherence / l0 uniqueness bound / recoverability / RIP l1 threshold and sufficiency / honest undetermined for combinatorial RIP and Donoho-Tanner",
                ),
                true,
                None,
            ),
            // K15 接入（裁决 `边`，含 no-go）：张量秩上界与不可判定性。
            operation(
                "lowrank",
                "tensor_rank",
                &[(
                    "request",
                    atlas_tensorrank::SCHEMA_TENSORRANK_REQUEST,
                    "tensor dimensions + optional exact-rank requests; no payload read",
                )],
                (
                    "bound",
                    atlas_tensorrank::SCHEMA_TENSORRANK,
                    "CP rank upper bound / multilinear rank bounds / Eckart-Young failure / NP-hard no-go",
                ),
                true,
                None,
            ),                // K93 接入。
                operation(
                    "lowrank",
                    "tensor_identifiability",
                    &[(
                        "request",
                        atlas_tensorid::SCHEMA_TENSORID_REQUEST,
                        "n + dims + optional k-rank sum; no payload read",
                    )],
                    (
                        "bound",
                        atlas_tensorid::SCHEMA_TENSORID,
                        "CP rank upper bound / identifiability"
                    ),
                    true,
                    None,
                ),
                operation(
                    "lowrank",
                    "compressed_sensing_bound",
                    &[(
                        "request",
                        atlas_csbound::SCHEMA_CSBOUND_REQUEST,
                        "declared parameters; no payload read",
                    )],
                    (
                        "bound",
                        atlas_csbound::SCHEMA_CSBOUND,
                        "reading"
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "forward execution".into(),
                "computing a singular value decomposition".into(),
                "choosing a rank or precision on the caller's behalf".into(),
                "claiming the constrained optimum".into(),
                "mixing the HMT probabilistic bound with the deterministic Eckart-Young bound as one estimator".into(),
                "reading a real model singular value spectrum".into(),
                "computing a RIP constant by combinatorial search".into(),
                "registering the Donoho-Tanner phase transition as a closed form".into(),
                "computing an exact tensor rank or border rank".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把三态语义映射到组件协议状态。
fn status_of(error: &LowrankError) -> ResultStatus {
    match error {
        LowrankError::Missing(_) => ResultStatus::NeedsInput,
        LowrankError::Undetermined(_) => ResultStatus::Undetermined,
        LowrankError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

/// 把 K12 的三态语义映射到组件协议状态。
/// 把 TensorRankError 的三态语义映射到组件协议状态。
fn tensorrank_status_of(error: &TensorRankError) -> ResultStatus {
    match error {
        TensorRankError::Missing(_) => ResultStatus::NeedsInput,
        TensorRankError::Undetermined(_) => ResultStatus::Undetermined,
        TensorRankError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn tensorrank_code_of(error: &TensorRankError) -> &'static str {
    match error {
        TensorRankError::Missing(_) => "tensorrank_input_missing",
        TensorRankError::Undetermined(_) => "tensorrank_undetermined",
        TensorRankError::NeedsBackend(_) => "tensorrank_backend_required",
    }
}

/// 把 [`TensorRankError`] 变成带原因与解锁条件的失败结果。
/// 把 TensorIdError 的三态语义映射到组件协议状态。
fn tensorid_status_of(error: &TensorIdError) -> ResultStatus {
    match error {
        TensorIdError::Missing(_) => ResultStatus::NeedsInput,
        TensorIdError::Undetermined(_) => ResultStatus::Undetermined,
        TensorIdError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn tensorid_code_of(error: &TensorIdError) -> &'static str {
    match error {
        TensorIdError::Missing(_) => "tensorid_input_missing",
        TensorIdError::Undetermined(_) => "tensorid_undetermined",
        TensorIdError::NeedsBackend(_) => "tensorid_backend_required",
    }
}

/// 把 [`TensorIdError`] 变成带原因与解锁条件的失败结果。
fn tensorid_failure_of(operation: &Operation, error: TensorIdError) -> OperationResult {
    failure(
        operation,
        tensorid_status_of(&error),
        tensorid_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn tensorrank_failure_of(operation: &Operation, error: TensorRankError) -> OperationResult {
    failure(
        operation,
        tensorrank_status_of(&error),
        tensorrank_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 K32 的三态语义映射到组件协议状态。
fn csrec_status_of(error: &CsRecError) -> ResultStatus {
    match error {
        CsRecError::Missing(_) => ResultStatus::NeedsInput,
        CsRecError::Undetermined(_) => ResultStatus::Undetermined,
        CsRecError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn csrec_code_of(error: &CsRecError) -> &'static str {
    match error {
        CsRecError::Missing(_) => "csrec_input_invalid",
        CsRecError::Undetermined(_) => "csrec_undetermined",
        CsRecError::NeedsBackend(_) => "csrec_backend_required",
    }
}

/// 把 [`CsRecError`] 变成带原因与解锁条件的失败结果。
fn csrec_failure_of(operation: &Operation, error: CsRecError) -> OperationResult {
    failure(
        operation,
        csrec_status_of(&error),
        csrec_code_of(&error),
        "request",
        error.reason(),
        "supply the declared matrix/constant, or complete the named backend",
    )
}

fn randnla_status_of(error: &RandnlaError) -> ResultStatus {
    match error {
        RandnlaError::Missing(_) => ResultStatus::NeedsInput,
        RandnlaError::Undetermined(_) => ResultStatus::Undetermined,
        RandnlaError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn randnla_code_of(error: &RandnlaError) -> &'static str {
    match error {
        RandnlaError::Missing(_) => "randnla_input_invalid",
        RandnlaError::Undetermined(_) => "randnla_undetermined",
        RandnlaError::NeedsBackend(_) => "randnla_backend_required",
    }
}

/// 把 [`RandnlaError`] 变成带原因与解锁条件的失败结果。
fn randnla_failure_of(operation: &Operation, error: RandnlaError) -> OperationResult {
    failure(
        operation,
        randnla_status_of(&error),
        randnla_code_of(&error),
        "request",
        error.reason(),
        "supply the declared spectrum and parameters, or complete the named backend",
    )
}

fn code_of(error: &LowrankError) -> &'static str {
    match error {
        LowrankError::Missing(_) => "lowrank_input_invalid",
        LowrankError::Undetermined(_) => "lowrank_undetermined",
        LowrankError::NeedsBackend(_) => "lowrank_backend_required",
    }
}

/// 把 [`LowrankError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: LowrankError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared spectrum and parameters, or complete the named backend",
    )
}

/// 把 [`CsBoundError`] 变成带原因与解锁条件的失败结果。
fn csbound_failure_of(operation: &Operation, error: CsBoundError) -> OperationResult {
    let (status, code) = match &error {
        CsBoundError::Missing(_) => (ResultStatus::NeedsInput, "csbound_input_missing"),
        CsBoundError::Undetermined(_) => (ResultStatus::Undetermined, "csbound_undetermined"),
        CsBoundError::NeedsBackend(_) => (ResultStatus::NeedsComponent, "csbound_backend_required"),
    };
    failure(
        operation,
        status,
        code,
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// Invoke one lowrank operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "lowrank.bound" => {
            // E1：request 全量手喂（既有路径）优先；否则 spectrum + params 装配。
            let request = if let Some(value) = inputs.get("request") {
                match serde_json::from_value::<LowrankRequest>(value.value.clone()) {
                    Ok(request) => request,
                    Err(error) => {
                        return failure(
                            operation,
                            ResultStatus::Error,
                            "invalid_input",
                            "request",
                            error.to_string(),
                            "supply evidence matching the port schema",
                        )
                    }
                }
            } else if let Some(spectrum_value) = inputs.get("spectrum") {
                let spectrum: atlas_lowrank::SpectrumPort =
                    match serde_json::from_value(spectrum_value.value.clone()) {
                        Ok(spectrum) => spectrum,
                        Err(error) => {
                            return failure(
                                operation,
                                ResultStatus::Error,
                                "invalid_input",
                                "spectrum",
                                error.to_string(),
                                "bind a weights.spectrum artifact",
                            )
                        }
                    };
                let params = match inputs.get("params") {
                    Some(value) => match serde_json::from_value::<atlas_lowrank::LowrankParams>(
                        value.value.clone(),
                    ) {
                        Ok(params) => params,
                        Err(error) => {
                            return failure(
                                operation,
                                ResultStatus::Error,
                                "invalid_input",
                                "params",
                                error.to_string(),
                                "declare norm / rank budget alongside the spectrum",
                            )
                        }
                    },
                    None => {
                        return failure(
                            operation,
                            ResultStatus::NeedsInput,
                            "needs_input",
                            "params",
                            "spectrum 已绑定但缺 `params`：范数轴与秩预算是调用方决策，谱不能推断",
                            "bind atlas.lowrank_bound_params/1（norm 必填）",
                        )
                    }
                };
                match atlas_lowrank::request_from_spectrum(&spectrum, &params) {
                    Ok(request) => request,
                    Err(error) => {
                        return failure(
                            operation,
                            ResultStatus::Error,
                            "invalid_input",
                            "spectrum",
                            error,
                            "bind a descending, finite weights.spectrum artifact",
                        )
                    }
                }
            } else {
                return failure(
                    operation,
                    ResultStatus::NeedsInput,
                    "needs_input",
                    "request",
                    "missing `request`（也没有 spectrum+params 组合）",
                    "bind `request` 或链上 weights.spectrum + lowrank params",
                );
            };
            match evaluate_lowrank(&request) {
                Ok(value) => ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "lowrank.sparse_recovery" => {
            let request = match parse::<CsRecRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_csrec(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => csrec_failure_of(operation, error),
            }
        }
        "lowrank.randnla" => {
            // E2：request 全量手喂优先；否则 spectrum + params 装配。
            let request = if let Some(value) = inputs.get("request") {
                match serde_json::from_value::<RandnlaRequest>(value.value.clone()) {
                    Ok(request) => request,
                    Err(error) => {
                        return failure(
                            operation,
                            ResultStatus::Error,
                            "invalid_input",
                            "request",
                            error.to_string(),
                            "supply evidence matching the port schema",
                        )
                    }
                }
            } else if let Some(spectrum_value) = inputs.get("spectrum") {
                let spectrum: atlas_randnla::SpectrumPort =
                    match serde_json::from_value(spectrum_value.value.clone()) {
                        Ok(spectrum) => spectrum,
                        Err(error) => {
                            return failure(
                                operation,
                                ResultStatus::Error,
                                "invalid_input",
                                "spectrum",
                                error.to_string(),
                                "bind a weights.spectrum artifact",
                            )
                        }
                    };
                let params = match inputs.get("params") {
                    Some(value) => match serde_json::from_value::<atlas_randnla::RandnlaParams>(
                        value.value.clone(),
                    ) {
                        Ok(params) => params,
                        Err(error) => {
                            return failure(
                                operation,
                                ResultStatus::Error,
                                "invalid_input",
                                "params",
                                error.to_string(),
                                "declare k / oversampling alongside the spectrum",
                            )
                        }
                    },
                    None => {
                        return failure(
                            operation,
                            ResultStatus::NeedsInput,
                            "needs_input",
                            "params",
                            "spectrum 已绑定但缺 `params`：k 与 oversampling 是调用方决策",
                            "bind atlas.randnla_bound_params/1（k/oversampling 必填）",
                        )
                    }
                };
                match atlas_randnla::request_from_spectrum(&spectrum, &params) {
                    Ok(request) => request,
                    Err(error) => {
                        return failure(
                            operation,
                            ResultStatus::Error,
                            "invalid_input",
                            "spectrum",
                            error,
                            "bind a descending, finite weights.spectrum artifact",
                        )
                    }
                }
            } else {
                return failure(
                    operation,
                    ResultStatus::NeedsInput,
                    "needs_input",
                    "request",
                    "missing `request`（也没有 spectrum+params 组合）",
                    "bind `request` 或链上 weights.spectrum + randnla params",
                );
            };
            match evaluate_randnla(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => randnla_failure_of(operation, error),
            }
        }
        "lowrank.tensor_rank" => {
            let request = match parse::<TensorRankRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_tensorrank(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => tensorrank_failure_of(operation, error),
            }
        }
        "lowrank.tensor_identifiability" => {
            let request = match parse::<TensorIdRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_tensorid(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => tensorid_failure_of(operation, error),
            }
        }
        "lowrank.compressed_sensing_bound" => {
            let request = match parse::<CsBoundRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_csbound(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => csbound_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown lowrank operation {}", operation.id),
            "use a declared lowrank operation",
        ),
    }
}

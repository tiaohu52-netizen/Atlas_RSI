//! 误差预算与不确定性组合（`atlas-uncertainty`）接入唯一入口。
//!
//! - `uncertainty.declare`：把调用方声明的分量、输入、推导 DAG、相关性登记成一份
//!   预算（`atlas.error_budget/1`），只做登记与点名，不做数值组合。
//! - `uncertainty.propagate`：沿推导 DAG 组合不确定度。算术不在这里重写：区间与
//!   一阶敏感度都由 `atlas-formula` 沿公式 AST 推出，本 crate 没有按算子名的分支。
//!   未声明相关性就不假设独立（只给对任意相关结构成立的 Minkowski 上界并点名缺的
//!   名字对）；没有分布就不编造标准差；缺分量时结论最多 `partial`；区间规则覆盖
//!   不到就 `undetermined` 并点名缺什么。
//! - `uncertainty.explain`：把预算摊开成人话，不改变任何数值。
//!
//! 输入口径沿用 `atlas-compute` 的 `Uncertainty`（`Sd`/`Interval`/`Quantiles`/
//! `External`），单位标签是 `atlas-core` 的开放单位；这里不含任何模型名或家族名。

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_uncertainty::{
    declare, explain, propagate, ErrorBudget, ErrorBudgetRequest, SCHEMA_ERROR_BUDGET,
    SCHEMA_EXPLANATION, SCHEMA_REQUEST,
};
use serde_json::json;
use std::collections::BTreeMap;
/// 把 QuadError 的三态语义映射到组件协议状态。
fn quad_status_of(error: &QuadError) -> ResultStatus {
    match error {
        QuadError::Missing(_) => ResultStatus::NeedsInput,
        QuadError::Undetermined(_) => ResultStatus::Undetermined,
        QuadError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn quad_code_of(error: &QuadError) -> &'static str {
    match error {
        QuadError::Missing(_) => "quad_input_missing",
        QuadError::Undetermined(_) => "quad_undetermined",
        QuadError::NeedsBackend(_) => "quad_backend_required",
    }
}

/// 把 [`QuadError`] 变成带原因与解锁条件的失败结果。
/// 把 QmcError 的三态语义映射到组件协议状态。
fn qmc_status_of(error: &QmcError) -> ResultStatus {
    match error {
        QmcError::Missing(_) => ResultStatus::NeedsInput,
        QmcError::Undetermined(_) => ResultStatus::Undetermined,
        QmcError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn qmc_code_of(error: &QmcError) -> &'static str {
    match error {
        QmcError::Missing(_) => "qmc_input_missing",
        QmcError::Undetermined(_) => "qmc_undetermined",
        QmcError::NeedsBackend(_) => "qmc_backend_required",
    }
}

/// 把 [`QmcError`] 变成带原因与解锁条件的失败结果。
/// 把 FemError 的三态语义映射到组件协议状态。
fn fem_status_of(error: &FemError) -> ResultStatus {
    match error {
        FemError::Missing(_) => ResultStatus::NeedsInput,
        FemError::Undetermined(_) => ResultStatus::Undetermined,
        FemError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn fem_code_of(error: &FemError) -> &'static str {
    match error {
        FemError::Missing(_) => "fem_input_missing",
        FemError::Undetermined(_) => "fem_undetermined",
        FemError::NeedsBackend(_) => "fem_backend_required",
    }
}

/// 把 [`FemError`] 变成带原因与解锁条件的失败结果。
/// 把 CovShrinkError 的三态语义映射到组件协议状态。
fn covshrink_status_of(error: &CovShrinkError) -> ResultStatus {
    match error {
        CovShrinkError::Missing(_) => ResultStatus::NeedsInput,
        CovShrinkError::Undetermined(_) => ResultStatus::Undetermined,
        CovShrinkError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn covshrink_code_of(error: &CovShrinkError) -> &'static str {
    match error {
        CovShrinkError::Missing(_) => "covshrink_input_missing",
        CovShrinkError::Undetermined(_) => "covshrink_undetermined",
        CovShrinkError::NeedsBackend(_) => "covshrink_backend_required",
    }
}

/// 把 [`CovShrinkError`] 变成带原因与解锁条件的失败结果。
/// 把 MixingError 的三态语义映射到组件协议状态。
fn mixing_status_of(error: &MixingError) -> ResultStatus {
    match error {
        MixingError::Missing(_) => ResultStatus::NeedsInput,
        MixingError::Undetermined(_) => ResultStatus::Undetermined,
        MixingError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn mixing_code_of(error: &MixingError) -> &'static str {
    match error {
        MixingError::Missing(_) => "mixing_input_missing",
        MixingError::Undetermined(_) => "mixing_undetermined",
        MixingError::NeedsBackend(_) => "mixing_backend_required",
    }
}

/// 把 [`MixingError`] 变成带原因与解锁条件的失败结果。
/// 把 InvRegError 的三态语义映射到组件协议状态。
fn invreg_status_of(error: &InvRegError) -> ResultStatus {
    match error {
        InvRegError::Missing(_) => ResultStatus::NeedsInput,
        InvRegError::Undetermined(_) => ResultStatus::Undetermined,
        InvRegError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn invreg_code_of(error: &InvRegError) -> &'static str {
    match error {
        InvRegError::Missing(_) => "invreg_input_missing",
        InvRegError::Undetermined(_) => "invreg_undetermined",
        InvRegError::NeedsBackend(_) => "invreg_backend_required",
    }
}

/// 把 [`InvRegError`] 变成带原因与解锁条件的失败结果。
/// 把 RwalkError 的三态语义映射到组件协议状态。
fn rwalk_status_of(error: &RwalkError) -> ResultStatus {
    match error {
        RwalkError::Missing(_) => ResultStatus::NeedsInput,
        RwalkError::Undetermined(_) => ResultStatus::Undetermined,
        RwalkError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn rwalk_code_of(error: &RwalkError) -> &'static str {
    match error {
        RwalkError::Missing(_) => "rwalk_input_missing",
        RwalkError::Undetermined(_) => "rwalk_undetermined",
        RwalkError::NeedsBackend(_) => "rwalk_backend_required",
    }
}

/// 把 [`RwalkError`] 变成带原因与解锁条件的失败结果。
fn rwalk_failure_of(operation: &Operation, error: RwalkError) -> OperationResult {
    failure(
        operation,
        rwalk_status_of(&error),
        rwalk_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn invreg_failure_of(operation: &Operation, error: InvRegError) -> OperationResult {
    failure(
        operation,
        invreg_status_of(&error),
        invreg_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn mixing_failure_of(operation: &Operation, error: MixingError) -> OperationResult {
    failure(
        operation,
        mixing_status_of(&error),
        mixing_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn covshrink_failure_of(operation: &Operation, error: CovShrinkError) -> OperationResult {
    failure(
        operation,
        covshrink_status_of(&error),
        covshrink_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn fem_failure_of(operation: &Operation, error: FemError) -> OperationResult {
    failure(
        operation,
        fem_status_of(&error),
        fem_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn qmc_failure_of(operation: &Operation, error: QmcError) -> OperationResult {
    failure(
        operation,
        qmc_status_of(&error),
        qmc_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn quad_failure_of(operation: &Operation, error: QuadError) -> OperationResult {
    failure(
        operation,
        quad_status_of(&error),
        quad_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

use atlas_nystrom::{evaluate_nystrom, NystromError, NystromRequest};
use atlas_rwalk::{evaluate_rwalk, RwalkError, RwalkRequest};
use atlas_covshrink::{evaluate_covshrink, CovShrinkError, CovShrinkRequest};
use atlas_mixing::{evaluate_mixing, MixingError, MixingRequest};
use atlas_invreg::{evaluate_invreg, InvRegError, InvRegRequest};
use atlas_quad::{evaluate_quad, QuadError, QuadRequest};
use atlas_qmc::{evaluate_qmc, QmcError, QmcRequest};
use atlas_fem::{evaluate_fem, FemError, FemRequest};

/// 误差预算声明、组合与解释组件。
pub struct UncertaintyComponents;

impl ComponentAdapter for UncertaintyComponents {
    fn component(&self) -> Component {
        Component {
            id: "uncertainty".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "uncertainty",
                    "declare",
                    &[(
                        "request",
                        SCHEMA_REQUEST,
                        "目标量、输入值与单位、误差分量、推导 DAG、相关性声明与定性刻度（全部由调用方声明）",
                    )],
                    (
                        "budget",
                        SCHEMA_ERROR_BUDGET,
                        "登记后的预算：缺分量/缺相关性/缺分布逐条具名，不补 0 也不编造标准差",
                    ),
                    true,
                    None,
                ),
                operation(
                    "uncertainty",
                    "propagate",
                    &[(
                        "request",
                        SCHEMA_REQUEST,
                        "同一份请求；区间与一阶敏感度沿 atlas-formula 的公式 AST 推出",
                    )],
                    (
                        "budget",
                        SCHEMA_ERROR_BUDGET,
                        "组合结果：combined/partial/undetermined，未声明相关性时只给上界并点名缺的对",
                    ),
                    true,
                    None,
                ),
                operation(
                    "uncertainty",
                    "explain",
                    &[(
                        "budget",
                        SCHEMA_ERROR_BUDGET,
                        "declare 或 propagate 产出的预算；解释不重算也不改数值",
                    )],
                    (
                        "explanation",
                        SCHEMA_EXPLANATION,
                        "逐条说明、主导来源（不可判定时点名原因）、未计入项与收紧所需的解锁条件",
                    ),
                    true,
                    None,
                ),
                // 语义桥：随机化判定错误界 → 不确定性预算请求（见 from_randomized 模块文档）。
                operation(
                    "uncertainty",
                    "from_randomized",
                    &[(
                        "reading",
                        atlas_errorbudget::SCHEMA_ERROR_BUDGET,
                        "随机化判定错误界读数（proven/conjectured/sampled + 定理 + 方案闸）",
                    )],
                    (
                        "request",
                        SCHEMA_REQUEST,
                        "桥接出的误差预算请求：proven 且方案通过 ⇒ 硬区间可组合；其余 ⇒ External 不可组合",
                    ),
                    true,
                    None,
                ),
                // K28 接入（裁决 `schema`，落在本组件内）：UQ 估计量的可调用端口。
                operation(
                    "uncertainty",
                    "pce",
                    &[(
                        "request",
                        atlas_uq::SCHEMA_PCE_REQUEST,
                        "explicit polynomial + uniform input declarations + degree / quadrature nodes / zero_tol",
                    )],
                    (
                        "expansion",
                        atlas_uq::SCHEMA_PCE_EXPANSION,
                        "PCE coefficients + Parseval variance + truncation residual",
                    ),
                    true,
                    None,
                ),
                operation(
                    "uncertainty",
                    "sobol",
                    &[(
                        "request",
                        atlas_uq::SCHEMA_SOBOL_REQUEST,
                        "PCE expansion or explicit polynomial + input declarations",
                    )],
                    (
                        "indices",
                        atlas_uq::SCHEMA_SOBOL_INDICES,
                        "main / total / interaction Sobol indices + sum identity",
                    ),
                    true,
                    None,
                ),
                operation(
                    "uncertainty",
                    "morris",
                    &[(
                        "request",
                        atlas_uq::SCHEMA_MORRIS_REQUEST,
                        "explicit polynomial + uniform inputs + delta / base points / seed",
                    )],
                    (
                        "screening",
                        atlas_uq::SCHEMA_MORRIS_SCREENING,
                        "mu* / sigma / standard error of the elementary effects",
                    ),
                    true,
                    None,
                ),
                // K20 接入（裁决 `边`）：矩阵浓度尾界（Bernstein / Hoeffding）。
                operation(
                    "uncertainty",
                    "matrix_concentration",
                    &[(
                        "request",
                        atlas_matconc::SCHEMA_MATCONC_REQUEST,
                        "bound kind + dimension d + threshold t + sigma_sq/r (Bernstein) or sum_range_sq (Hoeffding); no payload read",
                    )],
                    (
                        "bound",
                        atlas_matconc::SCHEMA_MATCONC,
                        "failure probability / exponent / vacuous flag / status",
                    ),
                    true,
                    None,
                ),                // K21 接入。
                operation(
                    "uncertainty",
                    "kernel_approximation",
                    &[(
                        "request",
                        atlas_nystrom::SCHEMA_NYSTROM_REQUEST,
                        "n + k + tail_sq + optional leverage_sq_sum / rff_dim / rff_epsilon; no payload read",
                    )],
                    (
                        "bound",
                        atlas_nystrom::SCHEMA_NYSTROM,
                        "baseline and leverage-corrected error-squared bounds / RFF failure probability",
                    ),
                    true,
                    None,
                ),
                // K26 接入。
                operation(
                    "uncertainty",
                    "quadrature_error",
                    &[(
                        "request",
                        atlas_quad::SCHEMA_QUAD_REQUEST,
                        "quadrature nodes n + optional Bernstein rho / constant; no payload read",
                    )],
                    (
                        "bound",
                        atlas_quad::SCHEMA_QUAD,
                        "Gauss exactness degree / spectral error bound / spectral-accuracy verdict",
                    ),
                    true,
                    None,
                ),
                // K27 接入。
                operation(
                    "uncertainty",
                    "qmc_discrepancy",
                    &[(
                        "request",
                        atlas_qmc::SCHEMA_QMC_REQUEST,
                        "n + d + optional variation / star discrepancy; no payload read",
                    )],
                    (
                        "bound",
                        atlas_qmc::SCHEMA_QMC,
                        "star discrepancy / Koksma-Hlawka bound / MC rate / rate ratio",
                    ),
                    true,
                    None,
                ),
                // K31 接入。
                operation(
                    "uncertainty",
                    "fem_error",
                    &[(
                        "request",
                        atlas_fem::SCHEMA_FEM_REQUEST,
                        "mesh size h + polynomial degree k + optional Cea constant / best approximation; no payload read",
                    )],
                    (
                        "bound",
                        atlas_fem::SCHEMA_FEM,
                        "interpolation order / stiffness condition / Cea bound",
                    ),
                    true,
                    None,
                ),
                // K33 接入。
                operation(
                    "uncertainty",
                    "covariance_shrinkage",
                    &[(
                        "request",
                        atlas_covshrink::SCHEMA_COVSHRINK_REQUEST,
                        "variance_sum/diff_sq_sum/p/n + optional nonlinear request; no payload read",
                    )],
                    (
                        "bound",
                        atlas_covshrink::SCHEMA_COVSHRINK,
                        "LW shrinkage intensity / MP-law upper edge / nonlinear honestly undetermined",
                    ),
                    true,
                    None,
                ),
                // K34 接入。
                operation(
                    "uncertainty",
                    "mixing_time",
                    &[(
                        "request",
                        atlas_mixing::SCHEMA_MIXING_REQUEST,
                        "lambda2/conductance/pi_min; no payload read",
                    )],
                    (
                        "bound",
                        atlas_mixing::SCHEMA_MIXING,
                        "spectral gap / Cheeger mixing bound / conductance lower bound / controlled verdict",
                    ),
                    true,
                    None,
                ),
                // K37 接入。
                operation(
                    "uncertainty",
                    "regularization_error",
                    &[(
                        "request",
                        atlas_invreg::SCHEMA_INVREG_REQUEST,
                        "lambda/source exponent/noise variance + optional optimal-parameter request; no payload read",
                    )],
                    (
                        "bound",
                        atlas_invreg::SCHEMA_INVREG,
                        "Tikhonov bias / variance / bias-variance total error / optimal-parameter honestly undetermined",
                    ),
                    true,
                    None,
                ),
                // K50 接入。
                operation(
                    "uncertainty",
                    "random_walk_mixing",
                    &[(
                        "request",
                        atlas_rwalk::SCHEMA_RWALK_REQUEST,
                        "n + lambda2; no payload read",
                    )],
                    (
                        "bound",
                        atlas_rwalk::SCHEMA_RWALK,
                        "spectral gap / relaxation time",
                    ),
                    true,
                    None,
                ),

            ],
            non_authorities: vec![
                "model execution".into(),
                "probability programming".into(),
                "introducing priors the caller did not declare".into(),
                "assuming independence when correlations were not declared".into(),
                "inventing a standard deviation without a declared distribution".into(),
                "turning sampling noise into mechanism uncertainty".into(),
                "evaluating a real model observable".into(),
                "hardcoding an orthogonal-polynomial family for an undeclared distribution".into(),
                "substituting a truncated expansion for the observable itself".into(),
                "mixing the matrix-valued tail bound with the scalar concentration factor".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        let result = match operation.id.as_str() {
            "uncertainty.declare" => parse::<ErrorBudgetRequest>(operation, inputs, "request")
                .map(|request| json!(declare(&request))),
            "uncertainty.propagate" => parse::<ErrorBudgetRequest>(operation, inputs, "request")
                .map(|request| json!(propagate(&request))),
            "uncertainty.explain" => parse::<ErrorBudget>(operation, inputs, "budget")
                .map(|budget| json!(explain(&budget))),
            "uncertainty.from_randomized" => {
                parse::<atlas_errorbudget::ErrorBudgetReading>(operation, inputs, "reading")
                    .map(|reading| json!(atlas_uncertainty::from_randomized(&reading)))
            }
            "uncertainty.pce" => (|| {
                let request = parse::<atlas_uq::PceRequest>(operation, inputs, "request")?;
                match atlas_uq::evaluate_pce(&request) {
                    Ok(value) => Ok(json!(value)),
                    Err(error) => Err(uq_failure(operation, error)),
                }
            })(),
            "uncertainty.sobol" => (|| {
                let request = parse::<atlas_uq::SobolRequest>(operation, inputs, "request")?;
                match atlas_uq::evaluate_sobol(&request) {
                    Ok(value) => Ok(json!(value)),
                    Err(error) => Err(uq_failure(operation, error)),
                }
            })(),
            "uncertainty.morris" => (|| {
                let request = parse::<atlas_uq::MorrisRequest>(operation, inputs, "request")?;
                match atlas_uq::evaluate_morris(&request) {
                    Ok(value) => Ok(json!(value)),
                    Err(error) => Err(uq_failure(operation, error)),
                }
            })(),
            "uncertainty.matrix_concentration" => (|| {
                let request = parse::<atlas_matconc::MatConcRequest>(operation, inputs, "request")?;
                match atlas_matconc::evaluate_matconc(&request) {
                    Ok(value) => Ok(json!(value)),
                    Err(error) => Err(matconc_failure(operation, error)),
                }
            })(),
        "uncertainty.kernel_approximation" => (|| {
            let request = parse::<NystromRequest>(operation, inputs, "request")?;
            match evaluate_nystrom(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(nystrom_failure_of(operation, error)),
            }
        })(),
        "uncertainty.quadrature_error" => (|| {
            let request = parse::<QuadRequest>(operation, inputs, "request")?;
            match evaluate_quad(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(quad_failure_of(operation, error)),
            }
        })(),
        "uncertainty.qmc_discrepancy" => (|| {
            let request = parse::<QmcRequest>(operation, inputs, "request")?;
            match evaluate_qmc(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(qmc_failure_of(operation, error)),
            }
        })(),
        "uncertainty.fem_error" => (|| {
            let request = parse::<FemRequest>(operation, inputs, "request")?;
            match evaluate_fem(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(fem_failure_of(operation, error)),
            }
        })(),
        "uncertainty.covariance_shrinkage" => (|| {
            let request = parse::<CovShrinkRequest>(operation, inputs, "request")?;
            match evaluate_covshrink(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(covshrink_failure_of(operation, error)),
            }
        })(),
        "uncertainty.mixing_time" => (|| {
            let request = parse::<MixingRequest>(operation, inputs, "request")?;
            match evaluate_mixing(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(mixing_failure_of(operation, error)),
            }
        })(),
        "uncertainty.regularization_error" => (|| {
            let request = parse::<InvRegRequest>(operation, inputs, "request")?;
            match evaluate_invreg(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(invreg_failure_of(operation, error)),
            }
        })(),
        "uncertainty.random_walk_mixing" => (|| {
            let request = parse::<RwalkRequest>(operation, inputs, "request")?;
            match evaluate_rwalk(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(rwalk_failure_of(operation, error)),
            }
        })(),
            other => Err(failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                other,
                format!("`{other}` 不在 uncertainty 组件的操作表"),
                "使用 catalog 声明的 operation id",
            )),
        };
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(failure) => failure,
        }
    }
}

/// 把 K20 的三态语义映射到组件协议状态。
fn matconc_failure(operation: &Operation, error: atlas_matconc::MatConcError) -> OperationResult {
    let (status, code) = match &error {
        atlas_matconc::MatConcError::Missing(_) => (ResultStatus::NeedsInput, "matconc_input_missing"),
        atlas_matconc::MatConcError::Undetermined(_) => (ResultStatus::Undetermined, "matconc_undetermined"),
        atlas_matconc::MatConcError::NeedsBackend(_) => (ResultStatus::NeedsComponent, "matconc_backend_required"),
    };
    failure(
        operation,
        status,
        code,
        "request",
        error.reason(),
        "supply the declared dimension/threshold/variance field or complete the named backend",
    )
}

/// 把 NystromError 的三态语义映射到组件协议状态。
fn nystrom_status_of(error: &NystromError) -> ResultStatus {
    match error {
        NystromError::Missing(_) => ResultStatus::NeedsInput,
        NystromError::Undetermined(_) => ResultStatus::Undetermined,
        NystromError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn nystrom_code_of(error: &NystromError) -> &'static str {
    match error {
        NystromError::Missing(_) => "nystrom_input_missing",
        NystromError::Undetermined(_) => "nystrom_undetermined",
        NystromError::NeedsBackend(_) => "nystrom_backend_required",
    }
}

/// 把 [`NystromError`] 变成带原因与解锁条件的失败结果。
fn nystrom_failure_of(operation: &Operation, error: NystromError) -> OperationResult {
    failure(
        operation,
        nystrom_status_of(&error),
        nystrom_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 K28 的三态语义映射到组件协议状态。
fn uq_failure(operation: &Operation, error: atlas_uq::UqError) -> OperationResult {
    let (status, code) = match &error {
        atlas_uq::UqError::Missing(_) => (ResultStatus::NeedsInput, "uncertainty_input_missing"),
        atlas_uq::UqError::Undetermined(_) => (ResultStatus::Undetermined, "uncertainty_undetermined"),
        atlas_uq::UqError::NeedsBackend(_) => (ResultStatus::NeedsComponent, "uncertainty_backend_required"),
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

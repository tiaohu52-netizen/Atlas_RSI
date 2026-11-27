//! 混合精度迭代精化与精度选择（K 系列 K18 裁决接入）。
//!
//! K18 的裁决是 `schema`：对象是「给定显式线性系统、条件数 `κ` 与可用精度集合 `{u_i}`，
//! 迭代精化的收敛条件、所需最低精度与 LU 因子精度能否闭式给出，并判定何时
//! 『单精度分解 + 双精度残差』可收敛」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的条件数与单位舍入（unit roundoff）声明。本模块不读 safetensors/GGUF
//! payload，不加载任何模型，不执行 LU 分解或迭代；真实模型矩阵 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 收敛条件 `κ·u_lu < 1` 是 Carson–Higham 三精度迭代精化的**充分条件**，本模块只登记
//! 标准不动点分析（收敛因子 `κ·u_lu`、极限相对误差 `κ·u_r/(1−κ·u_lu)`），**不**把
//! 含更新精度 `u_x` 的完整定理界冒充为已登记定理。`κ·u_lu ≥ 1` ⇒
//! `undetermined(no_convergence)`；`tol ≤ e*` / `e0 ≤ e*` / `ρ ≥ 1` ⇒
//! `undetermined(iteration_count_undefined)`；`u_lu ≤ 0` / `u_r < 0` / `κ ≤ 0` ⇒
//! `undetermined(parameter_invalid)`；可用精度集为空或无满足者 ⇒
//! `undetermined(no_precision_qualifies)`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_MIXPREC_BOUND, SCHEMA_MIXPREC_BOUND_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum MixprecError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1 payload 侧的实测矩阵与条件数。
    NeedsBackend(String),
}

impl MixprecError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        MixprecError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        MixprecError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        MixprecError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            MixprecError::Missing(reason)
            | MixprecError::Undetermined(reason)
            | MixprecError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.mixprec_bound_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MixprecRequest {
    /// 条件数 `κ`（2-范数，矩阵或 LU 因子）。
    pub kappa: f64,
    /// LU 因子精度对应的单位舍入 `u_lu`。
    pub u_lu: f64,
    /// 残差计算精度对应的单位舍入 `u_r`。
    pub u_r: f64,
    /// 解更新精度对应的单位舍入 `u_x`（三精度变体；缺省按 `u_lu` 处理）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub u_x: Option<f64>,
    /// 可用精度集合（用于「所需最低精度」选择）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available_precisions: Option<Vec<f64>>,
    /// 目标收缩因子 `ρ`（默认 0.5）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_rho: Option<f64>,
    /// 目标相对误差 `tol`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// 初始相对误差 `e0`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e0: Option<f64>,
}

/// 读数（产物 `atlas.mixprec_bound/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MixprecBound {
    /// 产物 schema 标识。
    pub schema: String,
    /// 条件数。
    pub kappa: f64,
    /// LU 因子单位舍入。
    pub u_lu: f64,
    /// 残差单位舍入。
    pub u_r: f64,
    /// 解更新单位舍入（三精度）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub u_x: Option<f64>,
    /// 收敛因子 `ρ = κ·u_lu`。
    pub convergence_factor: f64,
    /// 极限相对误差 `κ·u_r/(1−κ·u_lu)`。
    pub fixed_point: f64,
    /// 是否满足 `κ·u_lu < 1`。
    pub converges: bool,
    /// 达到 `tol` 所需迭代次数（需 `e0`、`tol` 且 `tol > e*`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations_to_tolerance: Option<f64>,
    /// 所选最低可用 LU 精度。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_precision: Option<f64>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, MixprecError> {
    atlas_compute::eval_scalar(name, args).map_err(MixprecError::from)
}

impl From<atlas_compute::ExecFailure> for MixprecError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        MixprecError::Undetermined(failure.reason().to_string())
    }
}

/// 收敛因子 `ρ = κ·u_lu`：数学定义唯一来源是公式 `mixprec_convergence_factor`。
pub fn convergence_factor(kappa: f64, u_lu: f64) -> Result<f64, MixprecError> {
    eval_scalar(
        "mixprec_convergence_factor",
        &[
            atlas_formula::Value::Scalar(kappa),
            atlas_formula::Value::Scalar(u_lu),
        ],
    )
}

/// 极限相对误差 `κ·u_r/(1−κ·u_lu)`；要求 `κ·u_lu < 1`。
/// 数学定义唯一来源是公式 `mixprec_fixed_point`。
pub fn fixed_point_error(kappa: f64, u_lu: f64, u_r: f64) -> Result<f64, MixprecError> {
    let rho = convergence_factor(kappa, u_lu)?;
    if rho >= 1.0 {
        return Err(MixprecError::undetermined(format!(
            "no_convergence: κ·u_lu = {rho} ≥ 1 ⇒ 不动点不存在"
        )));
    }
    eval_scalar(
        "mixprec_fixed_point",
        &[
            atlas_formula::Value::Scalar(kappa),
            atlas_formula::Value::Scalar(u_lu),
            atlas_formula::Value::Scalar(u_r),
        ],
    )
}

/// 达到目标收缩因子所需的最小的 `u_lu`：`target/κ`。
/// 数学定义唯一来源是公式 `mixprec_required_precision`。
pub fn required_lu_precision(kappa: f64, target_rho: f64) -> Result<f64, MixprecError> {
    if !(kappa > 0.0) || !kappa.is_finite() {
        return Err(MixprecError::undetermined(format!(
            "parameter_invalid: κ = {kappa} 必须为正有限"
        )));
    }
    if !(target_rho > 0.0 && target_rho < 1.0) {
        return Err(MixprecError::undetermined(format!(
            "parameter_invalid: 目标 ρ = {target_rho} 必须在 (0,1)"
        )));
    }
    eval_scalar(
        "mixprec_required_precision",
        &[
            atlas_formula::Value::Scalar(kappa),
            atlas_formula::Value::Scalar(target_rho),
        ],
    )
}

/// 达到 `tol` 所需迭代次数 `ln((tol − e*)/(e0 − e*)) / ln(ρ)`。
/// 数学定义唯一来源是公式 `mixprec_iteration_count`；域外判定留在这里。
pub fn iterations_to_tolerance(
    kappa: f64,
    u_lu: f64,
    u_r: f64,
    e0: f64,
    tol: f64,
) -> Result<f64, MixprecError> {
    let rho = convergence_factor(kappa, u_lu)?;
    if !(rho > 0.0 && rho < 1.0) {
        return Err(MixprecError::undetermined(format!(
            "iteration_count_undefined: ρ = {rho} 不在 (0,1)"
        )));
    }
    let e_star = fixed_point_error(kappa, u_lu, u_r)?;
    if !(tol > e_star) {
        return Err(MixprecError::undetermined(format!(
            "iteration_count_undefined: tol = {tol} ≤ 极限误差 e* = {e_star} ⇒ 不可达"
        )));
    }
    if !(e0 > e_star) {
        return Err(MixprecError::undetermined(format!(
            "iteration_count_undefined: e0 = {e0} ≤ 极限误差 e* = {e_star}"
        )));
    }
    eval_scalar(
        "mixprec_iteration_count",
        &[
            atlas_formula::Value::Scalar(rho),
            atlas_formula::Value::Scalar(e_star),
            atlas_formula::Value::Scalar(e0),
            atlas_formula::Value::Scalar(tol),
        ],
    )
}

/// 从可用精度集里选满足 `κ·u < target_ρ` 且极限误差 `≤ tol` 的**最粗** `u`
/// （即「所需最低精度」：最大的可接受单位舍入）。
///
/// 排序与筛选需要循环/比较，公式语言没有 ⇒ 选择逻辑留在 Rust；
/// 每个候选的 `ρ` 与 `e*` 仍由公式求值器给出（无影子算式）。
pub fn select_lu_precision(
    kappa: f64,
    available: &[f64],
    u_r: f64,
    target_rho: f64,
    tol: f64,
) -> Result<f64, MixprecError> {
    if available.is_empty() {
        return Err(MixprecError::undetermined(
            "no_precision_qualifies: 可用精度集为空",
        ));
    }
    let mut candidates: Vec<f64> = available
        .iter()
        .copied()
        .filter(|&u| u.is_finite() && u > 0.0)
        .filter(|&u| match convergence_factor(kappa, u) {
            Ok(rho) => rho < target_rho,
            Err(_) => false,
        })
        .filter(|&u| match fixed_point_error(kappa, u, u_r) {
            Ok(e_star) => e_star <= tol,
            Err(_) => false,
        })
        .collect();
    // 取最大的可接受 u（最粗精度）：「所需最低精度」是下限，不是上限。
    candidates.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    candidates
        .first()
        .copied()
        .ok_or_else(|| MixprecError::undetermined(
            "no_precision_qualifies: 可用精度集里没有同时满足 ρ 与 tol 的 u_lu",
        ))
}

fn validate_parameters(kappa: f64, u_lu: f64, u_r: f64) -> Result<(), MixprecError> {
    if !(kappa > 0.0) || !kappa.is_finite() {
        return Err(MixprecError::undetermined(format!(
            "parameter_invalid: κ = {kappa} 必须为正有限"
        )));
    }
    if !(u_lu > 0.0) || !u_lu.is_finite() {
        return Err(MixprecError::undetermined(format!(
            "parameter_invalid: u_lu = {u_lu} 必须为正有限"
        )));
    }
    if !(u_r >= 0.0) || !u_r.is_finite() {
        return Err(MixprecError::undetermined(format!(
            "parameter_invalid: u_r = {u_r} 必须非负有限"
        )));
    }
    Ok(())
}

/// 由请求产出混合精度迭代精化读数。
pub fn evaluate_mixprec(request: &MixprecRequest) -> Result<MixprecBound, MixprecError> {
    validate_parameters(request.kappa, request.u_lu, request.u_r)?;
    if let Some(u_x) = request.u_x {
        if !(u_x > 0.0) || !u_x.is_finite() {
            return Err(MixprecError::undetermined(format!(
                "parameter_invalid: u_x = {u_x} 必须为正有限"
            )));
        }
    }
    let rho = convergence_factor(request.kappa, request.u_lu)?;
    let converges = rho < 1.0;
    let fixed = fixed_point_error(request.kappa, request.u_lu, request.u_r)?;
    let iterations = match (request.e0, request.tolerance) {
        (Some(e0), Some(tol)) => Some(iterations_to_tolerance(
            request.kappa,
            request.u_lu,
            request.u_r,
            e0,
            tol,
        )?),
        _ => None,
    };
    let selected = match &request.available_precisions {
        Some(available) => {
            let target = request.target_rho.unwrap_or(0.5);
            let tol = request.tolerance.ok_or_else(|| {
                MixprecError::missing(
                    "tolerance: 选择最低精度需要目标相对误差 tol（u_r 已知）",
                )
            })?;
            Some(select_lu_precision(
                request.kappa,
                available,
                request.u_r,
                target,
                tol,
            )?)
        }
        None => None,
    };
    Ok(MixprecBound {
        schema: SCHEMA_MIXPREC_BOUND.into(),
        kappa: request.kappa,
        u_lu: request.u_lu,
        u_r: request.u_r,
        u_x: request.u_x,
        convergence_factor: rho,
        fixed_point: fixed,
        converges,
        iterations_to_tolerance: iterations,
        selected_precision: selected,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "iterative_refinement_convergence",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "convergence_factor": "mixprec_convergence_factor",
                "fixed_point": "mixprec_fixed_point",
                "iterations_to_tolerance": "mixprec_iteration_count",
            },
            "note": "显式 κ 与单位舍入上的标准不动点分析；不执行 LU、不读 payload。\
                     selected_precision 是可用集上的排序/筛选（公式语言无循环），converges 是判据",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn mixprec_bound_request_schema() -> &'static str {
    SCHEMA_MIXPREC_BOUND_REQUEST
}


//! 迭代线性系统求解器的收敛谱理论（K 系列 K10 裁决接入）。
//!
//! K10 的裁决是 `边`：对象是「给定显式矩阵 `A`（或 SPD/对称结构声明）与右端 `b`，
//! Jacobi / Gauss–Seidel / SOR / Richardson / Chebyshev 半迭代 / CG / GMRES 的收敛率能否由
//! 谱半径、条件数与谱簇闭式给出，并给出收敛/发散的可计算判据」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的谱半径 / 条件数 / SOR 松弛因子与迭代次数。本模块不读 safetensors/GGUF
//! payload，不加载任何模型，不执行迭代或矩阵-向量乘；真实矩阵谱 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 定常迭代收敛 ⇔ `ρ(M⁻¹N) < 1`（Varga）；SOR 最优松弛 `ω* = 2/(1+√(1−ρ(J)²))`（Young，
//! 需一致有序）；CG/Chebyshev 率 `(√κ−1)/(√κ+1)`（Hestenes–Stiefel / Krylov 界）。
//! **GMRES 的收敛率不能由 κ 单独闭式给出**（Greenbaum）：本模块对 GMRES 一律产出
//! `undetermined(gmres_needs_spectrum)`，**不**用 CG 率冒充。未知方法名 ⇒
//! `undetermined(unknown_method)`；缺谱半径/条件数 ⇒ `missing`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ITERCONV, SCHEMA_ITERCONV_REQUEST};

/// 支持的迭代法。
pub const METHODS: [&str; 7] = [
    "jacobi",
    "gauss_seidel",
    "sor",
    "richardson",
    "chebyshev",
    "cg",
    "gmres",
];

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum IterConvError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1 payload 侧的矩阵谱。
    NeedsBackend(String),
}

impl IterConvError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        IterConvError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        IterConvError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        IterConvError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            IterConvError::Missing(reason)
            | IterConvError::Undetermined(reason)
            | IterConvError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.iterconv_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IterConvRequest {
    /// 迭代法名（见 [`METHODS`]）。
    pub method: String,
    /// 定常迭代的谱半径 `ρ(M⁻¹N)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral_radius: Option<f64>,
    /// SPD 条件数 `κ`（CG / Chebyshev 用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa: Option<f64>,
    /// Jacobi 谱半径 `ρ(J)`（SOR 最优松弛用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho_jacobi: Option<f64>,
    /// 迭代次数（CG 误差界用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations: Option<u32>,
    /// 初始误差 `‖e_0‖_A`（CG 误差界用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e0: Option<f64>,
}

/// 读数（产物 `atlas.iterconv/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IterConv {
    /// 产物 schema 标识。
    pub schema: String,
    /// 迭代法名。
    pub method: String,
    /// 收敛率（定常迭代 = 谱半径；CG/Chebyshev = `(√κ−1)/(√κ+1)`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<f64>,
    /// 收敛判据（`rate < 1`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converges: Option<bool>,
    /// SOR 最优松弛因子 `ω*`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sor_optimal_omega: Option<f64>,
    /// CG/Chebyshev 误差界 `2·rate^k·e0`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_bound: Option<f64>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 定常迭代收敛率 = 谱半径：数学定义唯一来源是公式 `iter_conv_stationary_rate`，生产路径经求值器取值。
pub fn stationary_rate(spectral_radius: f64) -> Result<f64, IterConvError> {
    eval_scalar(
        "iter_conv_stationary_rate",
        &[atlas_formula::Value::Scalar(spectral_radius)],
    )
}

/// SOR 最优松弛因子 `ω* = 2/(1+√(1−ρ(J)²))`（需 `|ρ(J)| < 1`）：
/// 数学定义唯一来源是公式 `iter_conv_sor_optimal_omega`，生产路径经求值器取值。
pub fn sor_optimal_omega(rho_jacobi: f64) -> Result<f64, IterConvError> {
    if !rho_jacobi.is_finite() || rho_jacobi.abs() >= 1.0 {
        return Err(IterConvError::undetermined(format!(
            "rho_jacobi_out_of_range: |ρ(J)| = {rho_jacobi} 必须 < 1"
        )));
    }
    eval_scalar(
        "iter_conv_sor_optimal_omega",
        &[atlas_formula::Value::Scalar(rho_jacobi)],
    )
}

/// CG / Chebyshev 收敛率 `(√κ−1)/(√κ+1)`（需 `κ ≥ 1`）：
/// 数学定义唯一来源是公式 `iter_conv_cg_rate`，生产路径经求值器取值。
pub fn cg_rate(kappa: f64) -> Result<f64, IterConvError> {
    if !kappa.is_finite() || kappa < 1.0 {
        return Err(IterConvError::undetermined(format!(
            "kappa_invalid: κ = {kappa} 必须 ≥ 1（SPD）"
        )));
    }
    eval_scalar(
        "iter_conv_cg_rate",
        &[atlas_formula::Value::Scalar(kappa)],
    )
}

/// CG 误差界 `‖e_k‖_A ≤ 2·rate^k·e0`（需 `rate ∈ (0,1)`、`e0 > 0`）：
/// 数学定义唯一来源是公式 `iter_conv_cg_error_bound`，生产路径经求值器取值。
pub fn cg_error_bound(rate: f64, iterations: u32, e0: f64) -> Result<f64, IterConvError> {
    if !(rate > 0.0 && rate < 1.0) {
        return Err(IterConvError::undetermined(format!(
            "rate_invalid: 误差界要求 rate ∈ (0,1)，收到 {rate}"
        )));
    }
    if !(e0 > 0.0) || !e0.is_finite() {
        return Err(IterConvError::undetermined(format!(
            "e0_invalid: 初始误差必须为正有限，收到 {e0}"
        )));
    }
    eval_scalar(
        "iter_conv_cg_error_bound",
        &[
            atlas_formula::Value::Scalar(e0),
            atlas_formula::Value::Scalar(rate),
            atlas_formula::Value::Scalar(iterations as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, IterConvError> {
    atlas_compute::eval_scalar(name, args).map_err(IterConvError::from)
}

impl From<atlas_compute::ExecFailure> for IterConvError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        IterConvError::Undetermined(failure.reason().to_string())
    }
}

/// 由请求产出迭代法收敛读数。
pub fn evaluate_iterconv(request: &IterConvRequest) -> Result<IterConv, IterConvError> {
    let method = request.method.as_str();
    if !METHODS.contains(&method) {
        return Err(IterConvError::undetermined(format!(
            "unknown_method: {:?} 未登记（支持 {:?}）",
            request.method, METHODS
        )));
    }
    let mut reading = IterConv {
        schema: SCHEMA_ITERCONV.into(),
        method: request.method.clone(),
        rate: None,
        converges: None,
        sor_optimal_omega: None,
        error_bound: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "iterative_solver_convergence",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "rate_stationary": "iter_conv_stationary_rate",
                "rate_cg": "iter_conv_cg_rate",
                "sor_optimal_omega": "iter_conv_sor_optimal_omega",
                "error_bound": "iter_conv_cg_error_bound",
            },
            "note": "显式谱半径/条件数上的收敛率；不执行迭代、不读 payload",
        }),
    };
    match method {
        "gmres" => {
            // Greenbaum：GMRES 的收敛率不能由 κ 单独给出 ⇒ 诚实不可算。
            reading.status = "undetermined".into();
            reading.reason = Some(
                "gmres_needs_spectrum: GMRES 收敛率不能由 κ 闭式给出（Greenbaum），需显式谱簇/伪谱".into(),
            );
            return Ok(reading);
        }
        "sor" => {
            let rho_j = request.rho_jacobi.ok_or_else(|| {
                IterConvError::missing("rho_jacobi: SOR 最优松弛需要 Jacobi 谱半径 ρ(J)")
            })?;
            reading.sor_optimal_omega = Some(sor_optimal_omega(rho_j)?);
            if let Some(rho) = request.spectral_radius {
                reading.rate = Some(stationary_rate(rho)?);
                reading.converges = Some(rho < 1.0);
            } else {
                reading.status = "missing".into();
                reading.reason = Some(
                    "spectral_radius: SOR 给定 ω 的谱半径需显式给出（不由 ρ(J) 推断）".into(),
                );
            }
        }
        "cg" | "chebyshev" => {
            let kappa = request.kappa.ok_or_else(|| {
                IterConvError::missing("kappa: CG/Chebyshev 收敛率需要 SPD 条件数 κ")
            })?;
            let rate = cg_rate(kappa)?;
            reading.rate = Some(rate);
            reading.converges = Some(rate < 1.0);
            if let (Some(k), Some(e0)) = (request.iterations, request.e0) {
                reading.error_bound = Some(cg_error_bound(rate, k, e0)?);
            }
        }
        _ => {
            let rho = request.spectral_radius.ok_or_else(|| {
                IterConvError::missing("spectral_radius: 定常迭代收敛需要谱半径 ρ(M⁻¹N)")
            })?;
            if !rho.is_finite() || rho < 0.0 {
                return Err(IterConvError::undetermined(format!(
                    "spectral_radius_invalid: 谱半径必须非负有限，收到 {rho}"
                )));
            }
            reading.rate = Some(stationary_rate(rho)?);
            reading.converges = Some(rho < 1.0);
        }
    }
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn iterconv_request_schema() -> &'static str {
    SCHEMA_ITERCONV_REQUEST
}


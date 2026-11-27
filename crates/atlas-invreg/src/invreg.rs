//! 反问题正则化与误差界（K 系列 K37 裁决接入）。
//!
//! K37 的裁决是 `边`：对象是「给定显式反问题（离散不适定系统），Tikhonov / 截断 SVD /
//! 迭代正则化的误差界与偏差—方差分解能否闭式给出，并判定源条件与最优参数选择」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的正则化参数、源条件指数与噪声方差。本模块不读 payload，不加载任何
//! 模型，不求解反问题。
//!
//! # 诚实边界
//!
//! Tikhonov 误差 = 偏差² + 方差（Engl–Hanke–Neubauer）与源条件偏差 `≤ C·λ^α` 是标准结果；
//! **截断 SVD 的最优截断点、L-curve 与差异原则的判据未登记为公式**（依赖奇异值谱与噪声
//! 实现）。`λ ≤ 0` ⇒ `undetermined`；`α < 0` ⇒ `undetermined`。与 **K1**（适定系统）、
//! **K2**（低秩近似）不混：K37 是**不适定**反问题。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_INVREG, SCHEMA_INVREG_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum InvRegError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1/L2 的不适定系统。
    NeedsBackend(String),
}

impl InvRegError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        InvRegError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        InvRegError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        InvRegError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            InvRegError::Missing(reason)
            | InvRegError::Undetermined(reason)
            | InvRegError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.invreg_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InvRegRequest {
    /// 正则化参数 `λ`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f64>,
    /// 源条件指数 `α`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_exponent: Option<f64>,
    /// 噪声方差 `σ²`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_variance: Option<f64>,
    /// 是否请求最优参数选择（会 `undetermined`）。
    #[serde(default)]
    pub request_optimal_parameter: bool,
}

/// 读数（产物 `atlas.invreg/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InvReg {
    /// 产物 schema 标识。
    pub schema: String,
    /// 源条件偏差 `λ^α`（若给 λ 与 α）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bias: Option<f64>,
    /// 噪声方差（若给）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance: Option<f64>,
    /// 总误差 `偏差² + 方差`（若两者可读）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_error: Option<f64>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 源条件偏差 `λ^α`：数学定义唯一来源是公式 `inv_tikhonov_bias`，生产路径经求值器取值。
pub fn bias(lambda: f64, source_exponent: f64) -> Result<f64, InvRegError> {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return Err(InvRegError::undetermined(format!(
            "lambda_invalid: λ = {lambda} 必须为正有限"
        )));
    }
    if !(source_exponent >= 0.0) || !source_exponent.is_finite() {
        return Err(InvRegError::undetermined(format!(
            "source_exponent_invalid: α = {source_exponent} 必须非负有限"
        )));
    }
    eval_scalar(
        "inv_tikhonov_bias",
        &[
            atlas_formula::Value::Scalar(lambda),
            atlas_formula::Value::Scalar(source_exponent),
        ],
    )
}

/// 总误差 `偏差² + 方差`：数学定义唯一来源是公式 `inv_tikhonov_error`，生产路径经求值器取值。
pub fn total_error(bias_sq: f64, variance: f64) -> Result<f64, InvRegError> {
    if !(bias_sq >= 0.0) || !bias_sq.is_finite() {
        return Err(InvRegError::undetermined(format!(
            "bias_sq_invalid: 偏差平方必须非负有限，收到 {bias_sq}"
        )));
    }
    if !(variance >= 0.0) || !variance.is_finite() {
        return Err(InvRegError::undetermined(format!(
            "variance_invalid: 方差必须非负有限，收到 {variance}"
        )));
    }
    eval_scalar(
        "inv_tikhonov_error",
        &[
            atlas_formula::Value::Scalar(bias_sq),
            atlas_formula::Value::Scalar(variance),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, InvRegError> {
    atlas_compute::eval_scalar(name, args).map_err(InvRegError::from)
}

impl From<atlas_compute::ExecFailure> for InvRegError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        InvRegError::Undetermined(failure.reason().to_string())
    }
}

/// 由请求产出反问题正则化读数。
pub fn evaluate_invreg(request: &InvRegRequest) -> Result<InvReg, InvRegError> {
    let bias_value = match (request.lambda, request.source_exponent) {
        (Some(l), Some(a)) => Some(bias(l, a)?),
        _ => None,
    };
    let variance = request.noise_variance;
    if let Some(v) = variance {
        if !(v >= 0.0) || !v.is_finite() {
            return Err(InvRegError::undetermined(format!(
                "variance_invalid: 方差必须非负有限，收到 {v}"
            )));
        }
    }
    let total = match (bias_value, variance) {
        (Some(b), Some(v)) => {
            let bias_sq = eval_scalar(
                "inv_tikhonov_bias_sq",
                &[atlas_formula::Value::Scalar(b)],
            )?;
            Some(total_error(bias_sq, v)?)
        }
        _ => None,
    };
    let mut reading = InvReg {
        schema: SCHEMA_INVREG.into(),
        bias: bias_value,
        variance,
        total_error: total,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "inverse_regularization_error",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "bias": "inv_tikhonov_bias",
                "bias_sq": "inv_tikhonov_bias_sq",
                "total_error": "inv_tikhonov_error",
            },
            "note": "显式 λ/α/σ² 上的 Tikhonov 偏差—方差分解；不求解反问题",
        }),
    };
    if request.request_optimal_parameter {
        reading.status = "undetermined".into();
        reading.reason = Some(
            "optimal_parameter_not_registered: 截断 SVD 最优点 / L-curve / 差异原则依赖奇异值谱与噪声实现 ⇒ 未登记".into(),
        );
    }
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn invreg_request_schema() -> &'static str {
    SCHEMA_INVREG_REQUEST
}

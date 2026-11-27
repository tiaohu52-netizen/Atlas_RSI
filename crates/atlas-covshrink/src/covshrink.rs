//! 高维协方差估计与收缩（K 系列 K33 裁决接入）。
//!
//! K33 的裁决是 `边`：对象是「给定显式数据矩阵，Ledoit–Wolf 收缩强度、非线性收缩与阈值化的
//! 最优性/误差能否闭式给出，并与 RMT 参照比较」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的收缩分子/分母与 MP 律参数。本模块不读 payload，不加载任何模型，
//! 不构造协方差矩阵。
//!
//! # 诚实边界
//!
//! Ledoit–Wolf 的**二次损失最优收缩强度**写成 `min(1, ΣVar(s_ij)/Σ(f_ij−s_ij)²)`（LW 2004
//! 的口径）；**非线性收缩（QuEST）需要样本协方差谱的完整分布** ⇒ `undetermined`；
//! Bickel–Levina 阈值率未登记（依赖常数）。MP 律上沿 `(1+√(p/n))²` 作为 **K9 的参照**，
//! 不重算谱分布。分母为 0 ⇒ `undetermined`。与 **K9**（RMT 空模型）、**J1**（权重谱）不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_COVSHRINK, SCHEMA_COVSHRINK_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum CovShrinkError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1/L2 的数据矩阵。
    NeedsBackend(String),
}

impl CovShrinkError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        CovShrinkError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        CovShrinkError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        CovShrinkError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            CovShrinkError::Missing(reason)
            | CovShrinkError::Undetermined(reason)
            | CovShrinkError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.covshrink_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CovShrinkRequest {
    /// 收缩分子 `Σ Var(s_ij)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance_sum: Option<f64>,
    /// 收缩分母 `Σ (f_ij − s_ij)²`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff_sq_sum: Option<f64>,
    /// 维数 `p`（MP 律上沿用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p: Option<u32>,
    /// 样本量 `n`（MP 律上沿用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// 是否请求非线性收缩（会 `undetermined`）。
    #[serde(default)]
    pub request_nonlinear: bool,
}

/// 读数（产物 `atlas.covshrink/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CovShrink {
    /// 产物 schema 标识。
    pub schema: String,
    /// Ledoit–Wolf 收缩强度 `min(1, num/den)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shrinkage_intensity: Option<f64>,
    /// MP 律上沿 `(1+√(p/n))²`（K9 参照）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mp_upper_edge: Option<f64>,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, CovShrinkError> {
    atlas_compute::eval_scalar(name, args).map_err(CovShrinkError::from)
}

impl From<atlas_compute::ExecFailure> for CovShrinkError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        CovShrinkError::Undetermined(failure.reason().to_string())
    }
}

/// Ledoit–Wolf 收缩强度 `min(1, ΣVar(s_ij)/Σ(f_ij−s_ij)²)`：数学定义唯一来源是公式 `covshrink_lw_intensity`。
pub fn shrinkage_intensity(variance_sum: f64, diff_sq_sum: f64) -> Result<f64, CovShrinkError> {
    if !(variance_sum >= 0.0) || !variance_sum.is_finite() {
        return Err(CovShrinkError::undetermined(format!(
            "variance_sum_invalid: {} 必须非负有限",
            variance_sum
        )));
    }
    if !(diff_sq_sum > 0.0) || !diff_sq_sum.is_finite() {
        return Err(CovShrinkError::undetermined(format!(
            "diff_sq_sum_invalid: {} 必须为正有限",
            diff_sq_sum
        )));
    }
    eval_scalar(
        "covshrink_lw_intensity",
        &[
            atlas_formula::Value::Scalar(variance_sum),
            atlas_formula::Value::Scalar(diff_sq_sum),
        ],
    )
}

/// MP 律上沿 `(1+√(p/n))²`（K9 的参照，不重算谱分布）：数学定义唯一来源是公式 `covshrink_mp_edge`。
pub fn mp_upper_edge(p: u32, n: u32) -> Result<f64, CovShrinkError> {
    if p == 0 || n == 0 {
        return Err(CovShrinkError::undetermined(
            "dimension_invalid: p 与 n 必须 ≥ 1",
        ));
    }
    eval_scalar(
        "covshrink_mp_edge",
        &[
            atlas_formula::Value::Scalar(p as f64),
            atlas_formula::Value::Scalar(n as f64),
        ],
    )
}

/// 由请求产出协方差收缩读数。
pub fn evaluate_covshrink(request: &CovShrinkRequest) -> Result<CovShrink, CovShrinkError> {
    let intensity = match (request.variance_sum, request.diff_sq_sum) {
        (Some(num), Some(den)) => Some(shrinkage_intensity(num, den)?),
        _ => None,
    };
    let mp = match (request.p, request.n) {
        (Some(p), Some(n)) => Some(mp_upper_edge(p, n)?),
        _ => None,
    };
    let mut reading = CovShrink {
        schema: SCHEMA_COVSHRINK.into(),
        shrinkage_intensity: intensity,
        mp_upper_edge: mp,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "covariance_shrinkage",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "shrinkage_intensity": "covshrink_lw_intensity",
                "mp_upper_edge": "covshrink_mp_edge",
            },
            "note": "显式分子/分母上的 LW 收缩强度与 MP 参照；不构造协方差矩阵",
        }),
    };
    if request.request_nonlinear {
        reading.status = "undetermined".into();
        reading.reason = Some(
            "nonlinear_shrinkage_needs_spectrum: QuEST 非线性收缩需要样本协方差的完整谱分布 ⇒ 未登记".into(),
        );
    }
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn covshrink_request_schema() -> &'static str {
    SCHEMA_COVSHRINK_REQUEST
}

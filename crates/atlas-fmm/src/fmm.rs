//! 快速多极子方法与 N 体问题复杂度（K 系列 K30 裁决接入）。
//!
//! K30 的裁决是 `边`：对象是「给定显式点集与核函数，FMM / Barnes–Hut 的运算量、误差界与
//! 自适应判据能否闭式给出，并与直接求和 `O(N²)` 比较」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的点数、展开阶与 opening angle。本模块不读 payload，不加载任何模型，
//! 不执行 N 体求和。
//!
//! # 诚实边界
//!
//! FMM `O(N)`、Barnes–Hut opening angle 误差 `O(θ²)` 与 p 阶截断误差 `(a/r)^p` 是标准结果；
//! **核独立 FMM 的等价核界未登记**（依赖具体核）。`θ ∉ (0,1)` ⇒ `undetermined(theta_invalid)`；
//! `p < 1` ⇒ `undetermined`；`a/r ≥ 1` ⇒ `undetermined`。与 **K5**（声明图代价）、
//! **K13**（矩阵填充）不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_FMM, SCHEMA_FMM_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum FmmError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L3 的点集与核。
    NeedsBackend(String),
}

impl FmmError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        FmmError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        FmmError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        FmmError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            FmmError::Missing(reason)
            | FmmError::Undetermined(reason)
            | FmmError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.fmm_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FmmRequest {
    /// 点数 `N`。
    pub n: u32,
    /// 展开阶 `p`（缺省不报截断误差）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expansion_order: Option<u32>,
    /// 粒子尺度/距离比 `a/r`（截断误差用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_ratio: Option<f64>,
    /// Barnes–Hut opening angle `θ`（缺省不报 BH 误差）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opening_angle: Option<f64>,
}

/// 读数（产物 `atlas.fmm/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Fmm {
    /// 产物 schema 标识。
    pub schema: String,
    /// 点数。
    pub n: u32,
    /// 直接求和运算量级 `N²`。
    pub direct_flops_order: f64,
    /// FMM 运算量级 `N`。
    pub fmm_flops_order: f64,
    /// 运算量比（FMM / 直接）。
    pub speedup_ratio: f64,
    /// p 阶截断误差 `(a/r)^p`（若给参与尺度比）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncation_error: Option<f64>,
    /// Barnes–Hut opening angle 误差 `θ²`（若给 θ）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub barnes_hut_error: Option<f64>,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, FmmError> {
    atlas_compute::eval_scalar(name, args).map_err(FmmError::from)
}

impl From<atlas_compute::ExecFailure> for FmmError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        FmmError::Undetermined(failure.reason().to_string())
    }
}

/// 直接求和运算量级 `N²`：公式 fmm_direct_flops 单一给出。
pub fn direct_flops_order(n: u32) -> Result<f64, FmmError> {
    eval_scalar("fmm_direct_flops", &[atlas_formula::Value::Scalar(n as f64)])
}

/// FMM 运算量级 `N`：公式 fmm_flops 单一给出。
pub fn fmm_flops_order(n: u32) -> Result<f64, FmmError> {
    eval_scalar("fmm_flops", &[atlas_formula::Value::Scalar(n as f64)])
}

/// p 阶截断误差几何因子 `(a/r)^p`：公式 fmm_truncation_factor 单一给出（核依赖常数未登记）。
pub fn truncation_error(expansion_order: u32, scale_ratio: f64) -> Result<f64, FmmError> {
    if expansion_order < 1 {
        return Err(FmmError::undetermined("p_invalid: 展开阶必须 ≥ 1"));
    }
    if !(scale_ratio > 0.0) || !scale_ratio.is_finite() {
        return Err(FmmError::undetermined(format!(
            "scale_ratio_invalid: a/r = {scale_ratio} 必须为正有限"
        )));
    }
    if scale_ratio >= 1.0 {
        return Err(FmmError::undetermined(format!(
            "scale_ratio_not_contractive: a/r = {scale_ratio} ≥ 1 ⇒ 截断误差无界"
        )));
    }
    eval_scalar(
        "fmm_truncation_factor",
        &[
            atlas_formula::Value::Scalar(scale_ratio),
            atlas_formula::Value::Scalar(expansion_order as f64),
        ],
    )
}

/// Barnes–Hut opening angle 误差 `θ²`：公式 fmm_barnes_hut_error 单一给出。
pub fn barnes_hut_error(opening_angle: f64) -> Result<f64, FmmError> {
    if !(opening_angle > 0.0) || !opening_angle.is_finite() {
        return Err(FmmError::undetermined(format!(
            "theta_invalid: θ = {opening_angle} 必须为正有限"
        )));
    }
    eval_scalar("fmm_barnes_hut_error", &[atlas_formula::Value::Scalar(opening_angle)])
}

/// 由请求产出 FMM 复杂度读数。
pub fn evaluate_fmm(request: &FmmRequest) -> Result<Fmm, FmmError> {
    if request.n == 0 {
        return Err(FmmError::undetermined("n_zero: 点数必须 ≥ 1"));
    }
    let truncation = match (request.expansion_order, request.scale_ratio) {
        (Some(p), Some(r)) => Some(truncation_error(p, r)?),
        _ => None,
    };
    let bh = match request.opening_angle {
        Some(theta) => Some(barnes_hut_error(theta)?),
        None => None,
    };
    let direct = direct_flops_order(request.n)?;
    let fmm = fmm_flops_order(request.n)?;
    let speedup = eval_scalar(
        "fmm_speedup_ratio",
        &[
            atlas_formula::Value::Scalar(fmm),
            atlas_formula::Value::Scalar(direct),
        ],
    )?;
    Ok(Fmm {
        schema: SCHEMA_FMM.into(),
        n: request.n,
        direct_flops_order: direct,
        fmm_flops_order: fmm,
        speedup_ratio: speedup,
        truncation_error: truncation,
        barnes_hut_error: bh,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "fmm_complexity",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "direct_flops_order": "fmm_direct_flops",
                "fmm_flops_order": "fmm_flops",
                "speedup_ratio": "fmm_speedup_ratio",
                "truncation_error": "fmm_truncation_factor",
                "barnes_hut_error": "fmm_barnes_hut_error",
            },
            "note": "显式 N/p/θ 上的 FMM 运算量与误差界；不执行 N 体求和",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn fmm_request_schema() -> &'static str {
    SCHEMA_FMM_REQUEST
}

//! 验证数值线性代数与后验误差界（K 系列 K23 裁决接入）。
//!
//! K23 的裁决是 `改现有实现`：把区间/Taylor/Krawczyk 内核（M23）实例化到线性代数问题，
//! 给出解的存在唯一性、后向误差与条件数的**严格（区间）界**，并与**先验**界（K1）区分。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的残差范数、矩阵/解/右端范数与区间半径。本模块不读 payload，
//! 不加载任何模型，不执行区间算术的完整 Krawczyk 迭代。
//!
//! # 诚实边界
//!
//! 后向误差 `η = ‖r‖/(‖A‖‖x‖+‖b‖)`（Rump）与验证条件 `η < 1` 是标准结果；
//! **Krawczyk 算子不动点验证需要区间算术内核**，本模块只登记其后向误差读数与判定，
//! 不冒充已实现的区间验证器。分母为 0 ⇒ `undetermined(degenerate_system)`。
//! 与 **K1**（先验后向误差界）不混：本模块是**后验验证**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_VERIFIED, SCHEMA_VERIFIED_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum VerifiedError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1 的矩阵与解。
    NeedsBackend(String),
}

impl VerifiedError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        VerifiedError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        VerifiedError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        VerifiedError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            VerifiedError::Missing(reason)
            | VerifiedError::Undetermined(reason)
            | VerifiedError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.verified_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VerifiedRequest {
    /// 残差范数 `‖r‖ = ‖b − Ax‖`。
    pub residual_norm: f64,
    /// 矩阵范数 `‖A‖`。
    pub a_norm: f64,
    /// 解范数 `‖x‖`。
    pub x_norm: f64,
    /// 右端范数 `‖b‖`。
    pub b_norm: f64,
    /// 区间半径（缺省不报区间包含判定）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval_radius: Option<f64>,
}

/// 读数（产物 `atlas.verified/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Verified {
    /// 产物 schema 标识。
    pub schema: String,
    /// 后向误差 `η = ‖r‖/(‖A‖‖x‖+‖b‖)`。
    pub backward_error: f64,
    /// 验证是否通过（`η < 1`）。
    pub verified: bool,
    /// 解的存在唯一性判定是否可读（需区间内核）。
    pub existence_uniqueness: String,
    /// 区间包含半径（若声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval_radius: Option<f64>,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, VerifiedError> {
    atlas_compute::eval_scalar(name, args).map_err(VerifiedError::from)
}

impl From<atlas_compute::ExecFailure> for VerifiedError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        VerifiedError::Undetermined(failure.reason().to_string())
    }
}

/// 后向误差 `η = ‖r‖/(‖A‖‖x‖+‖b‖)`（Rump）：数学定义唯一来源是公式 `verified_backward_error`。
pub fn backward_error(
    residual_norm: f64,
    a_norm: f64,
    x_norm: f64,
    b_norm: f64,
) -> Result<f64, VerifiedError> {
    if !(residual_norm >= 0.0) || !residual_norm.is_finite() {
        return Err(VerifiedError::undetermined(format!(
            "residual_invalid: ‖r‖ = {residual_norm} 必须非负有限"
        )));
    }
    if !(a_norm >= 0.0) || !(x_norm >= 0.0) || !(b_norm >= 0.0) {
        return Err(VerifiedError::undetermined(
            "norm_invalid: 范数必须非负",
        ));
    }
    // 诚实输入校验：退化系统（分母为 0）给独立原因，不交给求值器报通用错误。
    let denominator = a_norm * x_norm + b_norm;
    if denominator == 0.0 {
        return Err(VerifiedError::undetermined(
            "degenerate_system: ‖A‖‖x‖+‖b‖ = 0 ⇒ 后向误差无定义",
        ));
    }
    eval_scalar(
        "verified_backward_error",
        &[
            atlas_formula::Value::Scalar(residual_norm),
            atlas_formula::Value::Scalar(a_norm),
            atlas_formula::Value::Scalar(x_norm),
            atlas_formula::Value::Scalar(b_norm),
        ],
    )
}

/// 由请求产出验证读数。
pub fn evaluate_verified(request: &VerifiedRequest) -> Result<Verified, VerifiedError> {
    let eta = backward_error(
        request.residual_norm,
        request.a_norm,
        request.x_norm,
        request.b_norm,
    )?;
    let verified = eta < 1.0;
    let mut status = "ready".to_string();
    let mut reason = None;
    if !verified {
        status = "undetermined".into();
        reason = Some(format!(
            "not_verified: η = {eta} ≥ 1 ⇒ 后向误差过大，解未被验证"
        ));
    }
    Ok(Verified {
        schema: SCHEMA_VERIFIED.into(),
        backward_error: eta,
        verified,
        existence_uniqueness: "needs_interval_kernel".into(),
        interval_radius: request.interval_radius,
        status,
        reason,
        provenance: json!({
            "estimator": "verified_nla_posteriori",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "backward_error": "verified_backward_error",
            },
            "note": "显式范数上的后向误差与验证判定；不实现完整区间/Krawczyk 验证器。\
                     verified 是判据（η<1），existence_uniqueness 恒为 needs_interval_kernel（声明回显），\
                     均不是闭式公式量",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn verified_request_schema() -> &'static str {
    SCHEMA_VERIFIED_REQUEST
}

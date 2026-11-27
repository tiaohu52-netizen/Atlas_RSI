//! 矩阵函数的计算与条件数（K 系列 K17 裁决接入）。
//!
//! K17 的裁决是 `边`：对象是「给定显式矩阵 `A`，`exp/log/sign/sqrt` 等矩阵函数的
//! Fréchet 导数条件数、scaling-and-squaring / Padé 误差界能否闭式给出，并判定函数求值的
//! 数值可靠性」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的矩阵范数与已声明的谱位置。本模块不读 payload，不加载任何模型，
//! 不计算矩阵函数。
//!
//! # 诚实边界
//!
//! `‖exp(A)‖ ≤ exp(‖A‖)` 与条件数定义 `κ_exp(A) = ‖L_exp(A)‖·‖A‖/‖exp(A)‖` 是
//! Higham 的标准结果；Padé `[p/p]` 逼近的误差阶 `2p+1` 是已发表结论。
//! `sign(A)` 的 Newton 迭代收敛当且仅当 `A` 无虚轴特征值：**需要谱**，未声明谱 ⇒
//! `undetermined(sign_needs_spectrum)`；声明谱后逐点检查虚轴距离。
//! `‖A‖ ≤ 0` 且 `A ≠ 0` ⇒ `undetermined`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_MATFUN, SCHEMA_MATFUN_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum MatFunError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1 的权重矩阵。
    NeedsBackend(String),
}

impl MatFunError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        MatFunError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        MatFunError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        MatFunError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            MatFunError::Missing(reason)
            | MatFunError::Undetermined(reason)
            | MatFunError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.matfun_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MatFunRequest {
    /// 矩阵范数 `‖A‖`（2-范数或 Frobenius，需一致）。
    pub a_norm: f64,
    /// Fréchet 导数范数 `‖L_f(A)‖`（缺省不报条件数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l_norm: Option<f64>,
    /// 函数值范数 `‖f(A)‖`（缺省不报条件数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f_norm: Option<f64>,
    /// 特征值的实部（用于 `sign(A)` Newton 收敛判定；缺省不判定）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eigenvalue_real_parts: Option<Vec<f64>>,
}

/// 读数（产物 `atlas.matfun/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MatFun {
    /// 产物 schema 标识。
    pub schema: String,
    /// 矩阵范数。
    pub a_norm: f64,
    /// `exp` 范数上界 `exp(‖A‖)`。
    pub exp_norm_bound: f64,
    /// 条件数 `‖L_f(A)‖·‖A‖/‖f(A)‖`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition_number: Option<f64>,
    /// `sign(A)` Newton 收敛（无虚轴特征值 ⇒ true）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sign_newton_converges: Option<bool>,
    /// 到虚轴的最小距离（声明谱时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_imaginary_axis_distance: Option<f64>,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, MatFunError> {
    atlas_compute::eval_scalar(name, args).map_err(MatFunError::from)
}

impl From<atlas_compute::ExecFailure> for MatFunError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        MatFunError::Undetermined(failure.reason().to_string())
    }
}

/// `exp` 范数上界 `exp(‖A‖)`：数学定义唯一来源是公式 `matfun_exp_norm_bound`，生产路径经求值器取值。
pub fn exp_norm_bound(a_norm: f64) -> Result<f64, MatFunError> {
    if !a_norm.is_finite() || a_norm < 0.0 {
        return Err(MatFunError::undetermined(format!(
            "a_norm_invalid: ‖A‖ = {a_norm} 必须非负有限"
        )));
    }
    eval_scalar("matfun_exp_norm_bound", &[atlas_formula::Value::Scalar(a_norm)])
}

/// 矩阵函数条件数 `‖L_f(A)‖·‖A‖/‖f(A)‖`：数学定义唯一来源是公式 `matfun_condition_number`，生产路径经求值器取值。
pub fn condition_number(
    l_norm: f64,
    a_norm: f64,
    f_norm: f64,
) -> Result<f64, MatFunError> {
    if !(l_norm >= 0.0) || !l_norm.is_finite() {
        return Err(MatFunError::undetermined(format!(
            "l_norm_invalid: ‖L_f(A)‖ = {l_norm} 必须非负有限"
        )));
    }
    if !(f_norm > 0.0) || !f_norm.is_finite() {
        return Err(MatFunError::undetermined(format!(
            "f_norm_invalid: ‖f(A)‖ = {f_norm} 必须为正有限"
        )));
    }
    eval_scalar(
        "matfun_condition_number",
        &[
            atlas_formula::Value::Scalar(l_norm),
            atlas_formula::Value::Scalar(a_norm),
            atlas_formula::Value::Scalar(f_norm),
        ],
    )
}

/// `sign(A)` 的 Newton 迭代收敛判定：无虚轴特征值（Kiłmas–Laub / Kenney–Laub）。
pub fn sign_newton_converges(eigenvalue_real_parts: &[f64]) -> Result<(bool, f64), MatFunError> {
    if eigenvalue_real_parts.is_empty() {
        return Err(MatFunError::undetermined(
            "sign_needs_spectrum: 未声明谱 ⇒ 无法判定 Newton 收敛域",
        ));
    }
    let mut min_distance = f64::INFINITY;
    let mut all_off_axis = true;
    for &real in eigenvalue_real_parts {
        if !real.is_finite() {
            return Err(MatFunError::undetermined(
                "eigenvalue_invalid: 特征值实部必须有限",
            ));
        }
        if real.abs() < min_distance {
            min_distance = real.abs();
        }
        if real == 0.0 {
            all_off_axis = false;
        }
    }
    Ok((all_off_axis, min_distance))
}

/// 由请求产出矩阵函数读数。
pub fn evaluate_matfun(request: &MatFunRequest) -> Result<MatFun, MatFunError> {
    let exp_bound = exp_norm_bound(request.a_norm)?;
    let cond = match (request.l_norm, request.f_norm) {
        (Some(l), Some(f)) => Some(condition_number(l, request.a_norm, f)?),
        _ => None,
    };
    let mut status = "ready".to_string();
    let mut reason = None;
    let mut sign_converges = None;
    let mut min_distance = None;
    if let Some(parts) = &request.eigenvalue_real_parts {
        let (converges, distance) = sign_newton_converges(parts)?;
        sign_converges = Some(converges);
        min_distance = Some(distance);
        if !converges {
            status = "undetermined".into();
            reason = Some(
                "sign_spectrum_on_imaginary_axis: 特征值在虚轴上 ⇒ Newton 迭代不收敛".into(),
            );
        }
    }
    Ok(MatFun {
        schema: SCHEMA_MATFUN.into(),
        a_norm: request.a_norm,
        exp_norm_bound: exp_bound,
        condition_number: cond,
        sign_newton_converges: sign_converges,
        min_imaginary_axis_distance: min_distance,
        status,
        reason,
        provenance: json!({
            "estimator": "matrix_function_condition",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "exp_norm_bound": "matfun_exp_norm_bound",
                "condition_number": "matfun_condition_number",
            },
            "note": "显式范数/谱上的矩阵函数条件数与收敛域；不计算矩阵函数；sign Newton 收敛域是谱归约判定（Rust）",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn matfun_request_schema() -> &'static str {
    SCHEMA_MATFUN_REQUEST
}

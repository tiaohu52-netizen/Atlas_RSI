//! 有限元方法的数学基础（K 系列 K31 裁决接入）。
//!
//! K31 的裁决是 `边`：对象是「给定显式网格与椭圆 PDE，Céa 引理、插值误差与刚度矩阵条件数
//! 能否闭式给出，并判定离散解的收敛阶与可靠性」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的网格尺寸、多项式次数与最佳逼近误差。本模块不读 payload，不加载任何
//! 模型，不组装刚度矩阵。
//!
//! # 诚实边界
//!
//! Céa 引理 `‖u−u_h‖ ≤ C·inf‖u−v_h‖`、Lagrange 插值误差 `O(h^{k+1})` 与刚度矩阵条件数
//! `O(h^{−2})` 是标准结果；**后验估计子的可靠性/效率常数未登记**（依赖具体估计子）。
//! `h ≤ 0` ⇒ `undetermined`；`k < 0` ⇒ `undetermined`。与 **K25**（有限差分稳定性）不混：
//! K31 是**变分误差**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_FEM, SCHEMA_FEM_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum FemError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L5 的网格与 PDE。
    NeedsBackend(String),
}

impl FemError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        FemError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        FemError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        FemError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            FemError::Missing(reason)
            | FemError::Undetermined(reason)
            | FemError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.fem_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FemRequest {
    /// 网格尺寸 `h`。
    pub h: f64,
    /// 多项式次数 `k`。
    pub k: u32,
    /// Céa 常数 `C`（缺省 1）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cea_constant: Option<f64>,
    /// 最佳逼近误差 `inf‖u−v_h‖`（缺省不报 Céa 界）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_approximation: Option<f64>,
}

/// 读数（产物 `atlas.fem/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Fem {
    /// 产物 schema 标识。
    pub schema: String,
    /// 网格尺寸。
    pub h: f64,
    /// 多项式次数。
    pub k: u32,
    /// Lagrange 插值误差量级 `h^{k+1}`。
    pub interpolation_order: f64,
    /// 刚度矩阵条件数 `O(h^{−2})`。
    pub stiffness_condition: f64,
    /// Céa 误差界 `C·best_approximation`（若给）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cea_bound: Option<f64>,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, FemError> {
    atlas_compute::eval_scalar(name, args).map_err(FemError::from)
}

impl From<atlas_compute::ExecFailure> for FemError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        FemError::Undetermined(failure.reason().to_string())
    }
}

/// Lagrange 插值误差量级 `h^{k+1}`：数学定义唯一来源是公式 `fem_interpolation_order`，生产路径经求值器取值。
pub fn interpolation_order(h: f64, k: u32) -> Result<f64, FemError> {
    if !(h > 0.0) || !h.is_finite() {
        return Err(FemError::undetermined(format!(
            "h_invalid: h = {h} 必须为正有限"
        )));
    }
    eval_scalar(
        "fem_interpolation_order",
        &[
            atlas_formula::Value::Scalar(h),
            atlas_formula::Value::Scalar(k as f64),
        ],
    )
}

/// 刚度矩阵条件数 `O(h^{−2})`：数学定义唯一来源是公式 `fem_stiffness_condition`，生产路径经求值器取值。
pub fn stiffness_condition(h: f64) -> Result<f64, FemError> {
    if !(h > 0.0) || !h.is_finite() {
        return Err(FemError::undetermined(format!(
            "h_invalid: h = {h} 必须为正有限"
        )));
    }
    eval_scalar("fem_stiffness_condition", &[atlas_formula::Value::Scalar(h)])
}

/// Céa 误差界 `C·inf‖u−v_h‖`：数学定义唯一来源是公式 `fem_cea`，生产路径经求值器取值。
pub fn cea_bound(
    cea_constant: f64,
    best_approximation: f64,
) -> Result<f64, FemError> {
    if !(cea_constant > 0.0) || !cea_constant.is_finite() {
        return Err(FemError::undetermined(format!(
            "cea_constant_invalid: C = {cea_constant} 必须为正有限"
        )));
    }
    if !(best_approximation >= 0.0) || !best_approximation.is_finite() {
        return Err(FemError::undetermined(format!(
            "best_approximation_invalid: inf‖u−v_h‖ = {best_approximation} 必须非负有限"
        )));
    }
    eval_scalar(
        "fem_cea",
        &[
            atlas_formula::Value::Scalar(cea_constant),
            atlas_formula::Value::Scalar(best_approximation),
        ],
    )
}

/// 由请求产出有限元误差读数。
pub fn evaluate_fem(request: &FemRequest) -> Result<Fem, FemError> {
    let interp = interpolation_order(request.h, request.k)?;
    let cond = stiffness_condition(request.h)?;
    let cea = match (request.cea_constant, request.best_approximation) {
        (Some(c), Some(best)) => Some(cea_bound(c, best)?),
        _ => None,
    };
    Ok(Fem {
        schema: SCHEMA_FEM.into(),
        h: request.h,
        k: request.k,
        interpolation_order: interp,
        stiffness_condition: cond,
        cea_bound: cea,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "fem_variational_error",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "interpolation_order": "fem_interpolation_order",
                "stiffness_condition": "fem_stiffness_condition",
                "cea_bound": "fem_cea",
            },
            "note": "显式 h/k/C/best 上的 Céa 界、插值阶与刚度条件数；不组装刚度矩阵",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn fem_request_schema() -> &'static str {
    SCHEMA_FEM_REQUEST
}

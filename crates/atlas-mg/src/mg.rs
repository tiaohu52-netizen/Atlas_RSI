//! 多重网格方法与多重网格复杂度（K 系列 K19 裁决接入）。
//!
//! K19 的裁决是 `边`：对象是「给定显式网格 PDE 离散与光滑算子，V/W-cycle 多重网格的收敛因子、
//! 平滑性质与运算量能否由两网格分析闭式界定」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的光滑常数、条件数与网格规模。本模块不读 payload，不加载任何模型，
//! 不执行多重网格循环。
//!
//! # 诚实边界
//!
//! 两网格收敛因子 `ρ_TG ≤ 1 − 1/(C·κ)`（C 为光滑常数）与 V-cycle 运算量 `O(n)` 是
//! Hackbusch/Briggs 等的标准结果；**W-cycle 的 `n log n` 因子是常见量级，随问题类变化**。
//! `C·κ ≤ 1` ⇒ `undetermined(two_grid_vacuous)`；`μ ≥ 1` ⇒ `undetermined(smoother_diverges)`。
//! 与 **K10**（单网格 Krylov/定常迭代）、**K13**（直接法）不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_MG, SCHEMA_MG_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum MgError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L5 的网格 PDE 离散。
    NeedsBackend(String),
}

impl MgError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        MgError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        MgError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        MgError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            MgError::Missing(reason)
            | MgError::Undetermined(reason)
            | MgError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.mg_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MgRequest {
    /// 未知量规模 `n`。
    pub n: u32,
    /// 光滑常数 `C`。
    pub smoothing_constant: f64,
    /// 条件数 `κ`。
    pub kappa: f64,
    /// 光滑算子的收敛因子 `μ`（缺省不报平滑性质）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smoother_factor: Option<f64>,
    /// 循环类型（`v` / `w`，缺省 `v`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycle: Option<String>,
}

/// 读数（产物 `atlas.mg/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Mg {
    /// 产物 schema 标识。
    pub schema: String,
    /// 未知量规模。
    pub n: u32,
    /// 两网格收敛因子上界 `1 − 1/(C·κ)`。
    pub two_grid_factor_bound: f64,
    /// 光滑算子收敛因子（若声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smoother_factor: Option<f64>,
    /// 平滑性质是否成立（`μ < 1`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smoothing: Option<bool>,
    /// 循环类型。
    pub cycle: String,
    /// V-cycle 运算量级 `n`。
    pub v_cycle_order: f64,
    /// W-cycle 运算量级 `n·log n`（常见量级，随问题类变化）。
    pub w_cycle_order: f64,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, MgError> {
    atlas_compute::eval_scalar(name, args).map_err(MgError::from)
}

impl From<atlas_compute::ExecFailure> for MgError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        MgError::Undetermined(failure.reason().to_string())
    }
}

/// 两网格收敛因子上界 `1 − 1/(C·κ)`：数学定义唯一来源是公式 `mg_two_grid_factor`，生产路径经求值器取值。
pub fn two_grid_factor_bound(smoothing_constant: f64, kappa: f64) -> Result<f64, MgError> {
    if !(smoothing_constant > 0.0) || !smoothing_constant.is_finite() {
        return Err(MgError::undetermined(format!(
            "smoothing_constant_invalid: C = {smoothing_constant} 必须为正有限"
        )));
    }
    if !(kappa >= 1.0) || !kappa.is_finite() {
        return Err(MgError::undetermined(format!(
            "kappa_invalid: κ = {kappa} 必须 ≥ 1"
        )));
    }
    let product = smoothing_constant * kappa;
    if product <= 1.0 {
        return Err(MgError::undetermined(format!(
            "two_grid_vacuous: C·κ = {product} ≤ 1 ⇒ 两网格界空泛"
        )));
    }
    eval_scalar(
        "mg_two_grid_factor",
        &[
            atlas_formula::Value::Scalar(smoothing_constant),
            atlas_formula::Value::Scalar(kappa),
        ],
    )
}

/// V-cycle 运算量级 `n`（对椭圆问题最优）：数学定义唯一来源是公式 `mg_v_cycle_order`，生产路径经求值器取值。
pub fn v_cycle_order(n: u32) -> Result<f64, MgError> {
    if n == 0 {
        return Err(MgError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    eval_scalar("mg_v_cycle_order", &[atlas_formula::Value::Scalar(n as f64)])
}

/// W-cycle 运算量级 `n·log n`（常见量级，随问题类变化）：数学定义唯一来源是公式 `mg_w_cycle_order`，生产路径经求值器取值。
pub fn w_cycle_order(n: u32) -> Result<f64, MgError> {
    if n == 0 {
        return Err(MgError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    eval_scalar("mg_w_cycle_order", &[atlas_formula::Value::Scalar(n as f64)])
}

/// 由请求产出多重网格读数。
pub fn evaluate_mg(request: &MgRequest) -> Result<Mg, MgError> {
    if request.n == 0 {
        return Err(MgError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    let factor = two_grid_factor_bound(request.smoothing_constant, request.kappa)?;
    let cycle = request.cycle.clone().unwrap_or_else(|| "v".into());
    if cycle != "v" && cycle != "w" {
        return Err(MgError::undetermined(format!(
            "unknown_cycle: {:?} 未登记（v / w）",
            cycle
        )));
    }
    let mut status = "ready".to_string();
    let mut reason = None;
    let mut smoothing = None;
    if let Some(mu) = request.smoother_factor {
        if !(mu >= 0.0) || !mu.is_finite() {
            return Err(MgError::undetermined(format!(
                "smoother_factor_invalid: μ = {mu} 必须非负有限"
            )));
        }
        smoothing = Some(mu < 1.0);
        if mu >= 1.0 {
            status = "undetermined".into();
            reason = Some("smoother_diverges: μ ≥ 1 ⇒ 光滑算子不收敛".into());
        }
    }
    Ok(Mg {
        schema: SCHEMA_MG.into(),
        n: request.n,
        two_grid_factor_bound: factor,
        smoother_factor: request.smoother_factor,
        smoothing,
        cycle,
        v_cycle_order: v_cycle_order(request.n)?,
        w_cycle_order: w_cycle_order(request.n)?,
        status,
        reason,
        provenance: json!({
            "estimator": "multigrid_convergence",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "two_grid_factor_bound": "mg_two_grid_factor",
                "v_cycle_order": "mg_v_cycle_order",
                "w_cycle_order": "mg_w_cycle_order",
            },
            "note": "显式 C/κ/n 上的两网格界与 V/W-cycle 量级；不执行多重网格；平滑性质是 μ<1 判定（Rust）",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn mg_request_schema() -> &'static str {
    SCHEMA_MG_REQUEST
}

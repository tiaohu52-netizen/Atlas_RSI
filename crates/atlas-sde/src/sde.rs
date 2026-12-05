//! 随机微分方程数值方法（K 系列 K36 裁决接入）。
//!
//! K36 的裁决是 `schema`：对象是「给定显式 SDE 系数，Euler–Maruyama / Milstein 格式的
//! 强/弱收敛阶与均方稳定性能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的 SDE 系数与步长。本模块不读 payload，不加载任何模型，不执行 SDE 积分。
//!
//! # 诚实边界
//!
//! Euler–Maruyama 强阶 `1/2`、弱阶 `1`，Milstein 强阶 `1`（Kloeden–Platen /
//! Milstein）是标准结果；线性试验 SDE `dX = λX dt + μX dW` 的 Euler–Maruyama 均方稳定
//! 条件 `|1+λΔt|² + μ²Δt < 1` 是闭式的。**Talay–Tubaro 误差展开的系数未登记**（依赖
//! 系数的光滑性）。`Δt ≤ 0` ⇒ `undetermined`。与 **K24**（确定性 ODE）、**K27**（QMC）不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_SDE, SCHEMA_SDE_REQUEST};

// Euler–Maruyama / Milstein 的强、弱收敛阶登记在 `crates/atlas-formula/formulas/sde.atlas`，
// 生产读数经公共执行切片 `atlas_compute::eval_scalar` 取值（见 [`em_strong_order`]、
// [`em_weak_order`]、[`milstein_strong_order`]）。本 crate 不再声明同值常量——常量回显会在
// 读数源头造出第二份数学定义（与库内登记行同式双写）。

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum SdeError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L3/L5 的 SDE 系数。
    NeedsBackend(String),
}

impl SdeError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        SdeError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        SdeError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        SdeError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            SdeError::Missing(reason)
            | SdeError::Undetermined(reason)
            | SdeError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.sde_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SdeRequest {
    /// 漂移系数 `λ`（线性试验 SDE）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f64>,
    /// 扩散系数 `μ`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mu: Option<f64>,
    /// 步长 `Δt`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dt: Option<f64>,
    /// 是否请求 Talay–Tubaro 展开（会 `undetermined`）。
    #[serde(default)]
    pub request_talay_tubaro: bool,
}

/// 读数（产物 `atlas.sde/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Sde {
    /// 产物 schema 标识。
    pub schema: String,
    /// Euler–Maruyama 强阶。
    pub em_strong_order: f64,
    /// Euler–Maruyama 弱阶。
    pub em_weak_order: f64,
    /// Milstein 强阶。
    pub milstein_strong_order: f64,
    /// 均方稳定因子 `|1+λΔt|² + μ²Δt`（若给系数与步长）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_square_factor: Option<f64>,
    /// 均方稳定判据是否成立。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_square_stable: Option<bool>,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, SdeError> {
    atlas_compute::eval_scalar(name, args).map_err(SdeError::from)
}

impl From<atlas_compute::ExecFailure> for SdeError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        SdeError::Undetermined(failure.reason().to_string())
    }
}

/// 均方稳定因子 `|1+λΔt|² + μ²Δt`：数学定义唯一来源是公式 `sde_em_ms_factor`，生产路径经求值器取值。
pub fn mean_square_factor(lambda: f64, mu: f64, dt: f64) -> Result<f64, SdeError> {
    if !lambda.is_finite() || !mu.is_finite() {
        return Err(SdeError::undetermined("coefficient_invalid: 系数必须有限"));
    }
    if !(dt > 0.0) || !dt.is_finite() {
        return Err(SdeError::undetermined(format!(
            "dt_invalid: Δt = {dt} 必须为正有限"
        )));
    }
    eval_scalar(
        "sde_em_ms_factor",
        &[
            atlas_formula::Value::Scalar(lambda),
            atlas_formula::Value::Scalar(mu),
            atlas_formula::Value::Scalar(dt),
        ],
    )
}
/// Euler–Maruyama 强收敛阶 `1/2`：数学定义唯一来源是公式 `sde_em_strong_order`。
pub fn em_strong_order() -> Result<f64, SdeError> {
    eval_scalar("sde_em_strong_order", &[])
}

/// Euler–Maruyama 弱收敛阶 `1`：数学定义唯一来源是公式 `sde_em_weak_order`。
pub fn em_weak_order() -> Result<f64, SdeError> {
    eval_scalar("sde_em_weak_order", &[])
}

/// Milstein 强收敛阶 `1`：数学定义唯一来源是公式 `sde_milstein_strong_order`。
pub fn milstein_strong_order() -> Result<f64, SdeError> {
    eval_scalar("sde_milstein_strong_order", &[])
}

/// 由请求产出 SDE 读数。
pub fn evaluate_sde(request: &SdeRequest) -> Result<Sde, SdeError> {
    let factor = match (request.lambda, request.mu, request.dt) {
        (Some(l), Some(m), Some(dt)) => Some(mean_square_factor(l, m, dt)?),
        _ => None,
    };
    let stable = factor.map(|f| f < 1.0);
    let mut reading = Sde {
        schema: SCHEMA_SDE.into(),
        em_strong_order: em_strong_order()?,
        em_weak_order: em_weak_order()?,
        milstein_strong_order: milstein_strong_order()?,
        mean_square_factor: factor,
        mean_square_stable: stable,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "sde_convergence",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "em_strong_order": "sde_em_strong_order",
                "em_weak_order": "sde_em_weak_order",
                "mean_square_factor": "sde_em_ms_factor",
                "milstein_strong_order": "sde_milstein_strong_order",
            },
            "note": "显式 SDE 系数/步长上的收敛阶与均方稳定判据；不执行 SDE 积分。\
                     em_strong_order/em_weak_order/milstein_strong_order 均经公式求值器取值，\
                     mean_square_stable 是判据，不是闭式公式量",
        }),
    };
    if request.request_talay_tubaro {
        reading.status = "undetermined".into();
        reading.reason = Some(
            "talay_tubaro_not_registered: 误差展开系数依赖系数光滑性，未登记为公式".into(),
        );
    }
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn sde_request_schema() -> &'static str {
    SCHEMA_SDE_REQUEST
}

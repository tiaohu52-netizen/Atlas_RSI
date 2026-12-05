//! 偏微分方程离散化的稳定性（K 系列 K25 裁决接入）。
//!
//! K25 的裁决是 `边`：对象是「给定显式 PDE 与有限差分/谱离散，放大因子、CFL 条件与 Lax 等价定理
//! 能否闭式给出，并判定离散是否稳定/收敛」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的放大因子、CFL 数与相容性声明。本模块不读 payload，不加载任何模型，
//! 不执行离散格式。
//!
//! # 诚实边界
//!
//! von Neumann 判据 `|g(θ)| ≤ 1`、CFL 条件 `c·Δt/Δx ≤ C` 与 Lax 等价定理（相容 + 稳定 ⇔ 收敛）
//! 是标准结果；**Lax 等价定理的「相容」是格式属性，需截断误差分析**，本模块只接受调用方声明。
//! 未知放大因子 ⇒ `missing`；`|g| > 1` ⇒ `undetermined(unstable)`；`Δx = 0` ⇒ `undetermined`。
//! 与 **K24**（ODE 方法）、**K31**（有限元变分误差）不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_PDESTAB, SCHEMA_PDESTAB_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum PdeStabError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L5 的 PDE 离散。
    NeedsBackend(String),
}

impl PdeStabError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        PdeStabError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        PdeStabError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        PdeStabError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            PdeStabError::Missing(reason)
            | PdeStabError::Undetermined(reason)
            | PdeStabError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.pdestab_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PdeStabRequest {
    /// 最大放大因子模 `max_θ |g(θ)|`。
    pub amplification_max: f64,
    /// 波速 `c`（CFL 用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wave_speed: Option<f64>,
    /// 时间步 `Δt`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dt: Option<f64>,
    /// 空间步 `Δx`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dx: Option<f64>,
    /// CFL 上限 `C`（缺省 1）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfl_limit: Option<f64>,
    /// 格式是否相容（Lax 等价定理用，缺省不判收敛）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consistent: Option<bool>,
}

/// 读数（产物 `atlas.pdestab/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PdeStab {
    /// 产物 schema 标识。
    pub schema: String,
    /// 最大放大因子模。
    pub amplification_max: f64,
    /// von Neumann 稳定判据是否成立。
    pub von_neumann_stable: bool,
    /// CFL 数 `c·Δt/Δx`（若给参数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfl_number: Option<f64>,
    /// CFL 条件是否满足。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfl_satisfied: Option<bool>,
    /// Lax 等价定理：是否收敛（需相容声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergent: Option<bool>,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, PdeStabError> {
    atlas_compute::eval_scalar(name, args).map_err(PdeStabError::from)
}

impl From<atlas_compute::ExecFailure> for PdeStabError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        PdeStabError::Undetermined(failure.reason().to_string())
    }
}

/// CFL 数 `c·Δt/Δx`：数学定义唯一来源是公式 `pde_cfl`。
pub fn cfl_number(wave_speed: f64, dt: f64, dx: f64) -> Result<f64, PdeStabError> {
    if !(wave_speed >= 0.0) || !wave_speed.is_finite() {
        return Err(PdeStabError::undetermined(format!(
            "wave_speed_invalid: c = {wave_speed} 必须非负有限"
        )));
    }
    if !(dt > 0.0) || !dt.is_finite() {
        return Err(PdeStabError::undetermined(format!(
            "dt_invalid: Δt = {dt} 必须为正有限"
        )));
    }
    if !(dx > 0.0) || !dx.is_finite() {
        return Err(PdeStabError::undetermined(format!(
            "dx_invalid: Δx = {dx} 必须为正有限"
        )));
    }
    eval_scalar(
        "pde_cfl",
        &[
            atlas_formula::Value::Scalar(wave_speed),
            atlas_formula::Value::Scalar(dt),
            atlas_formula::Value::Scalar(dx),
        ],
    )
}

/// 由请求产出 PDE 稳定性读数。
pub fn evaluate_pdestab(request: &PdeStabRequest) -> Result<PdeStab, PdeStabError> {
    if !request.amplification_max.is_finite() || request.amplification_max < 0.0 {
        return Err(PdeStabError::undetermined(format!(
            "amplification_invalid: |g| = {} 必须非负有限",
            request.amplification_max
        )));
    }
    let stable = request.amplification_max <= 1.0;
    let mut status = "ready".to_string();
    let mut reason = None;
    if !stable {
        status = "undetermined".into();
        reason = Some(format!(
            "unstable: max|g| = {} > 1 ⇒ von Neumann 不稳定",
            request.amplification_max
        ));
    }
    let cfl = match (request.wave_speed, request.dt, request.dx) {
        (Some(c), Some(dt), Some(dx)) => Some(cfl_number(c, dt, dx)?),
        _ => None,
    };
    let limit = request.cfl_limit.unwrap_or(1.0);
    if let Some(l) = request.cfl_limit {
        if !(l > 0.0) || !l.is_finite() {
            return Err(PdeStabError::undetermined(format!(
                "cfl_limit_invalid: C = {l} 必须为正有限"
            )));
        }
    }
    let cfl_ok = cfl.map(|value| value <= limit);
    if let Some(false) = cfl_ok {
        status = "undetermined".into();
        reason = Some(format!("cfl_violated: CFL = {} > {limit}", cfl.unwrap()));
    }
    let convergent = match (request.consistent, stable) {
        (Some(consistent), true) => Some(consistent),
        _ => None,
    };
    Ok(PdeStab {
        schema: SCHEMA_PDESTAB.into(),
        amplification_max: request.amplification_max,
        von_neumann_stable: stable,
        cfl_number: cfl,
        cfl_satisfied: cfl_ok,
        convergent,
        status,
        reason,
        provenance: json!({
            "estimator": "pde_discrete_stability",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "cfl_number": "pde_cfl",
            },
            "declared_not_formula": {
                "amplification_max": {
                    "kind": "independent_reference",
                    "subkind": "input_echo",
                    "reason": "max|g(θ)| 由调用方显式声明，读数原样回显；库内登记行是恒等，无独立算术可迁",
                },
            },
            "note": "显式放大因子/CFL/相容声明上的离散稳定性与 Lax 等价判据；不执行离散格式。\
                     amplification_max 是输入回显（不经公式求值，见 declared_not_formula），\
                     von_neumann_stable/cfl_satisfied/convergent 是声明判定，不是闭式算术",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn pdestab_request_schema() -> &'static str {
    SCHEMA_PDESTAB_REQUEST
}

//! 马尔可夫链混合时间与谱隙（K 系列 K34 裁决接入）。
//!
//! K34 的裁决是 `边`：对象是「给定显式转移矩阵，谱隙、conductance 与混合时间能否由 Cheeger
//! 不等式闭式界定，并判定 MCMC 收敛是否受控」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的次大特征值、conductance 与平稳分布最小值。本模块不读 payload，
//! 不加载任何模型，不执行 MCMC 采样。
//!
//! # 诚实边界
//!
//! Cheeger 型界 `t_mix ≤ (1/Φ²)·ln(1/π_min)`（Sinclair/Levin–Peres–Wilmer）与
//! conductance—谱隙双向界 `Φ²/2 ≤ γ ≤ 2Φ` 是标准结果；**精确混合时间需要转移矩阵的
//! 完整谱** ⇒ 只接受显式声明。`Φ = 0` 或 `π_min = 0` ⇒ `undetermined`。
//! 与 **M16**（图侧 Cheeger）、**K9**（RMT 谱分布）不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_MIXING, SCHEMA_MIXING_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum MixingError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L3/L5 的 MCMC 采样。
    NeedsBackend(String),
}

impl MixingError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        MixingError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        MixingError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        MixingError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            MixingError::Missing(reason)
            | MixingError::Undetermined(reason)
            | MixingError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.mixing_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MixingRequest {
    /// 次大特征值模 `|λ₂|`（可逆链）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda2: Option<f64>,
    /// conductance `Φ`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductance: Option<f64>,
    /// 平稳分布最小值 `π_min`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pi_min: Option<f64>,
}

/// 读数（产物 `atlas.mixing/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Mixing {
    /// 产物 schema 标识。
    pub schema: String,
    /// 谱隙 `γ = 1 − |λ₂|`（若给 λ₂）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral_gap: Option<f64>,
    /// Cheeger 混合时间上界 `(1/Φ²)·ln(1/π_min)`（若给 Φ 与 π_min）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixing_time_bound: Option<f64>,
    /// conductance 下界 `γ/2`（若给 γ）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conductance_lower_bound: Option<f64>,
    /// 是否受控（谱隙 > 0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controlled: Option<bool>,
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
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, MixingError> {
    atlas_compute::eval_scalar(name, args).map_err(MixingError::from)
}

impl From<atlas_compute::ExecFailure> for MixingError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        MixingError::Undetermined(failure.reason().to_string())
    }
}

/// 谱隙 `γ = 1 − |λ₂|`：数学定义唯一来源是公式 `mc_spectral_gap`。
pub fn spectral_gap(lambda2: f64) -> Result<f64, MixingError> {
    if !lambda2.is_finite() || lambda2 < 0.0 {
        return Err(MixingError::undetermined(format!(
            "lambda2_invalid: |λ₂| = {lambda2} 必须非负有限"
        )));
    }
    eval_scalar("mc_spectral_gap", &[atlas_formula::Value::Scalar(lambda2)])
}

/// Cheeger 混合时间上界 `(1/Φ²)·ln(1/π_min)`：数学定义唯一来源是公式 `mc_cheeger_bound`。
pub fn mixing_time_bound(conductance: f64, pi_min: f64) -> Result<f64, MixingError> {
    if !(conductance > 0.0) || !conductance.is_finite() {
        return Err(MixingError::undetermined(format!(
            "conductance_invalid: Φ = {conductance} 必须为正有限"
        )));
    }
    if !(pi_min > 0.0) || !pi_min.is_finite() {
        return Err(MixingError::undetermined(format!(
            "pi_min_invalid: π_min = {pi_min} 必须为正有限"
        )));
    }
    eval_scalar(
        "mc_cheeger_bound",
        &[
            atlas_formula::Value::Scalar(conductance),
            atlas_formula::Value::Scalar(pi_min),
        ],
    )
}

/// conductance 下界 `γ/2`：数学定义唯一来源是公式 `mc_conductance_lower`。
pub fn conductance_lower_bound(gamma: f64) -> Result<f64, MixingError> {
    if !gamma.is_finite() {
        return Err(MixingError::undetermined(format!(
            "gamma_invalid: γ = {gamma} 必须有限"
        )));
    }
    eval_scalar("mc_conductance_lower", &[atlas_formula::Value::Scalar(gamma)])
}

/// 由请求产出混合时间读数。
pub fn evaluate_mixing(request: &MixingRequest) -> Result<Mixing, MixingError> {
    let gamma = match request.lambda2 {
        Some(l) => Some(spectral_gap(l)?),
        None => None,
    };
    let bound = match (request.conductance, request.pi_min) {
        (Some(phi), Some(pi)) => Some(mixing_time_bound(phi, pi)?),
        _ => None,
    };
    let controlled = gamma.map(|g| g > 0.0);
    let conductance_lower = match gamma {
        Some(g) => Some(conductance_lower_bound(g)?),
        None => None,
    };
    let mut status = "ready".to_string();
    let mut reason = None;
    if let Some(false) = controlled {
        status = "undetermined".into();
        reason = Some("not_controlled: 谱隙 ≤ 0 ⇒ 链不收敛".into());
    }
    Ok(Mixing {
        schema: SCHEMA_MIXING.into(),
        spectral_gap: gamma,
        mixing_time_bound: bound,
        conductance_lower_bound: conductance_lower,
        controlled,
        status,
        reason,
        provenance: json!({
            "estimator": "markov_mixing_time",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "spectral_gap": "mc_spectral_gap",
                "mixing_time_bound": "mc_cheeger_bound",
                "conductance_lower_bound": "mc_conductance_lower",
            },
            "note": "显式 λ₂/Φ/π_min 上的谱隙与 Cheeger 混合时间界；不执行 MCMC 采样",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn mixing_request_schema() -> &'static str {
    SCHEMA_MIXING_REQUEST
}

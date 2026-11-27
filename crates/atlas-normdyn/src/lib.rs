//! atlas-normdyn —— 归一化与残差流动力学（K 系列 K4 裁决的接入）。
//!
//! K4 的裁决是 `边`：每个读数都是声明/显式张量到既有判据槽的闭式函数。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_NORM_DYNAMICS`]（归一化的数学定义 + 动力学假设声明，L0 对象）
//!   与 [`schema::SCHEMA_RESIDUAL_RECURRENCE`]（方差轨迹 + 失稳阈值 + 状态）；
//! - 一个 estimator 名 `norm_dynamics.variance_recurrence`（与 `prescribe.variance` 的
//!   arm-decomposition estimator 不混；建边四条件之 4）；
//! - 闭式量登记为公式（`crates/atlas-formula/formulas/normdyn.atlas`）。
//!
//! # 零模型、零 payload
//!
//! 输入是显式声明（`recentering` / `rescale` / `epsilon` / `gamma` / `n_layers` /
//! `residual_scale` / `increment_variance` / `v0` / `assumptions` / `v_max`）。
//! 本 crate 不读 safetensors/GGUF payload，不加载任何模型，不执行前向/反向。
//! `n_layers` 的真实来源是 `weights.structure`（实测当前 `n_layers=0` ⇒ 对真实模型 `missing`）。
//!
//! # 诚实边界
//!
//! `assumptions`（A1–A4）任一为 `unknown` ⇒ `undetermined`；`v_max` 是输入不是常量，
//! 缺失 ⇒ `explosion_depth = missing`；反向梯度方差与真实 `f_l²` 实测 ⇒ `needs_backend`
//! （缺梯度面 L4 / 激活面 L2 实测；已算出的是解析递推与条件式）。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod normdyn;
pub mod schema;

pub use normdyn::{
    evaluate_norm_dynamics, explosion_depth, post_norm_variance, pre_norm_variance, snr_post,
    snr_pre, NormDynamics, ResidualRecurrence,
};

/// 归一化数学定义与动力学假设声明的 schema 标识。
pub const SCHEMA_NORM_DYNAMICS: &str = "atlas.norm_dynamics/1";
/// 残差流方差递推产物的 schema 标识。
pub const SCHEMA_RESIDUAL_RECURRENCE: &str = "atlas.residual_recurrence/1";

/// 归一化方差递推的 estimator 名（与统计类 estimator 不混）。
pub const ESTIMATOR_NORM_DYNAMICS: &str = "norm_dynamics.variance_recurrence";

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum NormdynError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用或假设违反（哪个条件不成立）。
    Undetermined(String),
    /// 需要梯度面（L4）或激活面（L2）实测。
    NeedsBackend(String),
}

impl NormdynError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        NormdynError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        NormdynError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        NormdynError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            NormdynError::Missing(reason)
            | NormdynError::Undetermined(reason)
            | NormdynError::NeedsBackend(reason) => reason,
        }
    }
}

#[cfg(test)]
mod tests;

//! atlas-odestab —— 常微分方程数值方法的稳定域与刚性（K 系列 K24 裁决的接入）。
//!
//! K24 的裁决是 `schema`：对象是「给定显式 Butcher 表/线性多步系数，方法的稳定域、A/L/B-稳定性与阶条件能否闭式给出，并判定给定 ODE 的刚性比与步长上限」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! A-稳定性判据 |R(z)| ≤ 1（Re z<0）、Dahlquist 第二障碍（A-稳定线性多步阶 ≤ 2）与显式 Euler 稳定域 h·|λ| ≤ 2 是标准结果。Butcher 阶条件（1–4 阶 8 棵 rooted tree）由本 crate 单一实现逐树判定（2026-11-16 接通；矩阵归约，见 `odestab::butcher_order_conditions`）；5 阶及以上未登记。与 K7、K4 不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod odestab;
pub mod schema;

pub use odestab::{
    evaluate_odestab, explicit_step_limit, stability_magnitude, stiffness_ratio,
    ButcherOrderConditions, OdeStab, OdeStabError, OdeStabRequest, OrderConditionResidual,
    DAHLQUIST_BARRIER,

};

/// 请求端口的载荷标识。
pub const SCHEMA_ODESTAB_REQUEST: &str = "atlas.odestab_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_ODESTAB: &str = "atlas.odestab/1";

#[cfg(test)]
mod tests;

//! atlas-sde —— 随机微分方程数值方法（K 系列 K36 裁决的接入）。
//!
//! K36 的裁决是 `schema`：对象是「给定显式 SDE 系数，Euler–Maruyama / Milstein 格式的强/弱收敛阶与均方稳定性能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Euler–Maruyama 强阶 1/2、弱阶 1，Milstein 强阶 1 是标准结果；线性试验 SDE 的 Euler–Maruyama 均方稳定条件 |1+λΔt|²+μ²Δt < 1 是闭式的。Talay–Tubaro 误差展开系数未登记（依赖系数光滑性）。Δt≤0 ⇒ undetermined。与 K24、K27 不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod sde;
pub mod schema;

pub use sde::{
    evaluate_sde, mean_square_factor, Sde, SdeError, SdeRequest, EM_STRONG_ORDER,
    EM_WEAK_ORDER, MILSTEIN_STRONG_ORDER,

};

/// 请求端口的载荷标识。
pub const SCHEMA_SDE_REQUEST: &str = "atlas.sde_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_SDE: &str = "atlas.sde/1";

#[cfg(test)]
mod tests;

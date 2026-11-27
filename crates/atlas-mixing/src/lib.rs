//! atlas-mixing —— 马尔可夫链混合时间与谱隙（K 系列 K34 裁决的接入）。
//!
//! K34 的裁决是 `边`：对象是「给定显式转移矩阵，谱隙、conductance 与混合时间能否由 Cheeger 不等式闭式界定，并判定 MCMC 收敛是否受控」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Cheeger 型界 t_mix ≤ (1/Φ²)·ln(1/π_min) 与 conductance—谱隙双向界 Φ²/2 ≤ γ ≤ 2Φ 是标准结果；精确混合时间需要转移矩阵的完整谱 ⇒ 只接受显式声明。Φ≤0 或 π_min≤0 ⇒ undetermined。与 M16、K9 不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod mixing;
pub mod schema;

pub use mixing::{
    conductance_lower_bound, evaluate_mixing, mixing_time_bound, spectral_gap, Mixing,
    MixingError, MixingRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_MIXING_REQUEST: &str = "atlas.mixing_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_MIXING: &str = "atlas.mixing/1";

#[cfg(test)]
mod tests;

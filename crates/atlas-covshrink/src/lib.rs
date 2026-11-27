//! atlas-covshrink —— 高维协方差估计与收缩（K 系列 K33 裁决的接入）。
//!
//! K33 的裁决是 `边`：对象是「给定显式数据矩阵，Ledoit–Wolf 收缩强度、非线性收缩与阈值化的最优性/误差能否闭式给出，并与 RMT 参照比较」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! Ledoit–Wolf 的二次损失最优收缩强度写成 min(1, ΣVar(s_ij)/Σ(f_ij−s_ij)²)（LW 2004 口径）；非线性收缩（QuEST）需要样本协方差谱的完整分布 ⇒ undetermined；Bickel–Levina 阈值率未登记（依赖常数）。MP 律上沿 (1+√(p/n))² 作为 K9 的参照。与 K9、J1 不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod covshrink;
pub mod schema;

pub use covshrink::{
    evaluate_covshrink, mp_upper_edge, shrinkage_intensity, CovShrink, CovShrinkError,
    CovShrinkRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_COVSHRINK_REQUEST: &str = "atlas.covshrink_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_COVSHRINK: &str = "atlas.covshrink/1";

#[cfg(test)]
mod tests;

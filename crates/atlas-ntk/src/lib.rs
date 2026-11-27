//! atlas-ntk —— NTK / 梯度流动力学的核谱（K 系列 K80 裁决的接入）。
//!
//! K80 的裁决是 `schema`：对象是「给定显式核特征值与训练步数，NTK 梯度流的收敛率能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! NTK 梯度流的指数收敛 `exp(−λ_min·t)`（λ_min 为核最小特征值）是标准结果；**有限宽修正未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ntk;
pub mod schema;

pub use ntk::{
    NtkError, NtkRequest, Ntk, convergence_factor, evaluate_ntk, ntk_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_NTK_REQUEST: &str = "atlas.ntk_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_NTK: &str = "atlas.ntk/1";

#[cfg(test)]
mod tests;
